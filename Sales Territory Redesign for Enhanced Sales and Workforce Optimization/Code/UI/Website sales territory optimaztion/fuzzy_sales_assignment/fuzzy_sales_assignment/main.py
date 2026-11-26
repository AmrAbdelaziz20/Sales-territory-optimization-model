from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
from processor import run_fuzzy_assignment, generate_all_plots
from genetic_algorithm import run_genetic_algorithm
from fuzzy_genetic_combined import run_fuzzy_genetic_combined

app = FastAPI()

# Add CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

@app.get("/")
def root():
    return {"message": "🎯 Fuzzy Assignment API is running!"}


@app.post("/upload/")
async def upload_excel(file: UploadFile = File(...)):
    if not file.filename.endswith(".xlsx"):
        return JSONResponse(status_code=400, content={"error": "Only .xlsx files are supported."})

    try:
        contents = await file.read()
        xls = pd.ExcelFile(contents)

        # Assuming two sheets: "SCUs" and "Salesmen" or "SalesData" and "salesmanBase"
        sheet_names = xls.sheet_names
        
        # Try different possible sheet names
        scu_sheet = None
        salesman_sheet = None
        
        for sheet in sheet_names:
            if sheet.lower() in ['scus', 'salesdata', 'scu_data', 'sales_data']:
                scu_sheet = sheet
            elif sheet.lower() in ['salesmen', 'salesmanbase', 'salesman_base', 'salesman']:
                salesman_sheet = sheet
        
        if not scu_sheet or not salesman_sheet:
            return JSONResponse(
                status_code=400, 
                content={
                    "error": f"Could not find required sheets. Available sheets: {sheet_names}. Expected sheets like 'SCUs'/'SalesData' and 'Salesmen'/'salesmanBase'"
                }
            )

        scu_df = pd.read_excel(xls, sheet_name=scu_sheet)
        salesman_df = pd.read_excel(xls, sheet_name=salesman_sheet)

        # Run the fuzzy assignment algorithm
        result = run_fuzzy_assignment(scu_df, salesman_df)

        return {
            "status": "✅ Success",
            "summary": {
                "avg_scu_per_salesman": result["avg_scu_per_salesman"],
                "avg_workload": result["avg_workload"],
                "avg_distance": result["avg_distance"],
                "objective_function": result["objective_function"]
            },
            "sample_assignments": result["final_df"].head(10).to_dict(orient="records"),
            "salesman_summary": result["salesman_df"].to_dict(orient="records"),
            "plots": result["plots"]
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/process/")
async def process_data(
    file: UploadFile = File(...),
    algorithm: str = Form("fuzzy_cmeans"),
    alpha: float = Form(0.6),
    beta: float = Form(0.2),
    gamma: float = Form(0.2),
    m: float = Form(2.0),
    max_iterations: int = Form(50)
):
    """
    Process uploaded Excel file with custom parameters and algorithm selection
    
    Parameters:
    - algorithm: Algorithm to use ('fuzzy_cmeans', 'genetic', 'fuzzy_genetic_combined')
    - alpha: Weight for geographical distance (default: 0.6)
    - beta: Weight for sales difference (default: 0.2)
    - gamma: Weight for workload difference (default: 0.2)
    - m: Fuzziness parameter (default: 2.0)
    - max_iterations: Maximum iterations for convergence (default: 50)
    """
    # Debug: Print received parameters
    print(f"Received parameters: algorithm={algorithm}, alpha={alpha}, beta={beta}, gamma={gamma}, m={m}, max_iterations={max_iterations}")
    
    if not file.filename.endswith(".xlsx"):
        return JSONResponse(status_code=400, content={"error": "Only .xlsx files are supported."})

    try:
        contents = await file.read()
        # Fix the pandas warning by using BytesIO
        xls = pd.ExcelFile(io.BytesIO(contents))

        # Try to find appropriate sheets
        sheet_names = xls.sheet_names
        
        scu_sheet = None
        salesman_sheet = None
        
        for sheet in sheet_names:
            if sheet.lower() in ['scus', 'salesdata', 'scu_data', 'sales_data']:
                scu_sheet = sheet
            elif sheet.lower() in ['salesmen', 'salesmanbase', 'salesman_base', 'salesman']:
                salesman_sheet = sheet
        
        if not scu_sheet or not salesman_sheet:
            return JSONResponse(
                status_code=400, 
                content={
                    "error": f"Could not find required sheets. Available sheets: {sheet_names}. Expected sheets like 'SCUs'/'SalesData' and 'Salesmen'/'salesmanBase'"
                }
            )

        scu_df = pd.read_excel(xls, sheet_name=scu_sheet)
        salesman_df = pd.read_excel(xls, sheet_name=salesman_sheet)

        # Store original data for comparison plots
        original_scu_df = scu_df.copy()

        # Run the selected algorithm
        if algorithm == "fuzzy_cmeans":
            result = run_fuzzy_assignment(
                scu_df, 
                salesman_df, 
                alpha=alpha, 
                beta=beta, 
                gamma=gamma, 
                m=m, 
                max_iterations=max_iterations
            )
        elif algorithm == "genetic":
            result = run_genetic_algorithm(
                scu_df,
                salesman_df,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                pop_size=100,
                num_generations=max_iterations,
                mutation_rate=0.05
            )
        elif algorithm == "fuzzy_genetic_combined":
            result = run_fuzzy_genetic_combined(
                scu_df,
                salesman_df,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                m=m,
                pop_size=100,
                n_gen=max_iterations
            )
        else:
            return JSONResponse(
                status_code=400,
                content={"error": f"Unknown algorithm: {algorithm}. Supported algorithms: fuzzy_cmeans, genetic, fuzzy_genetic_combined"}
            )

        # Generate plots for all algorithms (including comparison plots)
        assignment_counts = result["final_df"]['salesman'].value_counts().to_dict()
        plots = generate_all_plots(result["final_df"], result["salesman_df"], assignment_counts, original_df=original_scu_df)
        result["plots"] = plots

        # Convert numpy types to Python types to avoid JSON serialization issues
        def convert_numpy_types(obj):
            if hasattr(obj, 'item'):
                return obj.item()
            elif hasattr(obj, 'tolist'):
                return obj.tolist()
            return obj

        return {
            "status": "✅ Success",
            "algorithm": algorithm,
            "parameters": {
                "alpha": float(alpha),
                "beta": float(beta),
                "gamma": float(gamma),
                "m": float(m),
                "max_iterations": int(max_iterations)
            },
            "summary": {
                "total_scus": len(result["final_df"]),
                "total_salesmen": len(result["salesman_df"]),
                "avg_scu_per_salesman": convert_numpy_types(result["avg_scu_per_salesman"]),
                "avg_workload": convert_numpy_types(result["avg_workload"]),
                "avg_distance": convert_numpy_types(result["avg_distance"]),
                "objective_function": convert_numpy_types(result["objective_function"])
            },
            "assignment_distribution": assignment_counts,
            "sample_assignments": result["final_df"].head(15).to_dict(orient="records"),
            "updated_salesman_centroids": result["salesman_df"].to_dict(orient="records"),
            "plots": result["plots"]
        }

    except Exception as e:
        print(f"Error in process_data: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/plots/")
async def get_plots():
    """
    Get the latest generated plots
    This endpoint can be used to retrieve plots separately if needed
    """
    # This is a placeholder - in a real application, you might store plots in a cache or database
    return {"message": "Plots are included in the /process/ endpoint response"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

