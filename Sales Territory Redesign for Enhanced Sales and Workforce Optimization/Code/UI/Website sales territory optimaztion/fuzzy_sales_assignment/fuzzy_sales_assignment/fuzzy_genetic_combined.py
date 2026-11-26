import pandas as pd
import numpy as np
import random
from geopy.distance import geodesic
from deap import base, creator, tools, algorithms
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import io
import base64

# Ensure creator is only defined once
try:
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)
except RuntimeError:
    pass # Already created

def calculate_raw_differences(scu_df, salesman_df):
    geo_diffs = []
    sales_diffs = []
    workload_diffs = []

    for _, salesman in salesman_df.iterrows():
        salesman_id = salesman["Salesman"]
        # Need to handle cases where salesman might not have assigned SCUs initially
        scu_for_salesman = scu_df[scu_df["salesman"] == salesman_id]
        
        target_sales = scu_for_salesman["Sales at once"].mean() if not scu_for_salesman.empty else 0
        target_workload = scu_for_salesman["workload"].mean() if not scu_for_salesman.empty else 0

        geo_col = []
        sales_col = []
        workload_col = []

        for _, scu in scu_df.iterrows():
            geo_dist = geodesic(
                (scu["Latitude"], scu["Longitude"]),
                (salesman["lat"], salesman["long"])
            ).kilometers

            geo_col.append(geo_dist)
            sales_col.append(abs(scu["Sales at once"] - target_sales))
            workload_col.append(abs(scu["workload"] - target_workload))

        geo_diffs.append(geo_col)
        sales_diffs.append(sales_col)
        workload_diffs.append(workload_col)

    geo_df = pd.DataFrame(geo_diffs).T
    sales_df = pd.DataFrame(sales_diffs).T
    workload_df = pd.DataFrame(workload_diffs).T

    geo_df.columns = salesman_df["Salesman"]
    sales_df.columns = salesman_df["Salesman"]
    workload_df.columns = salesman_df["Salesman"]

    return geo_df, sales_df, workload_df

def normalize_diff_matrices(geo_df, sales_df, workload_df):
    scaler = MinMaxScaler()
    norm_geo = pd.DataFrame(scaler.fit_transform(geo_df), columns=geo_df.columns)
    norm_sales = pd.DataFrame(scaler.fit_transform(sales_df), columns=sales_df.columns)
    norm_workload = pd.DataFrame(scaler.fit_transform(workload_df), columns=workload_df.columns)
    return norm_geo, norm_sales, norm_workload

def calculate_custom_distance_matrix(norm_geo, norm_sales, norm_workload, alpha, beta, gamma):
    distance_df = alpha * norm_geo**2 + beta * norm_sales**2 + gamma * norm_workload**2
    return np.sqrt(distance_df)

def calculate_membership_matrix(distance_df, m=2):
    eps = 1e-6
    distance_df = distance_df.replace(0, eps)
    power = 2 / (m - 1)
    membership_matrix = pd.DataFrame(index=distance_df.index, columns=distance_df.columns)

    for i in distance_df.index:
        for j in distance_df.columns:
            denom = sum((distance_df.loc[i, j] / distance_df.loc[i, :])**power)
            membership_matrix.loc[i, j] = 1 / denom

    return membership_matrix

def update_salesman_centroids_fcm(scu_df, salesman_df, membership_matrix, m=2):
    updated_salesmen = []
    for salesman in membership_matrix.columns:
        weights = membership_matrix[salesman] ** m
        sum_weights = weights.sum()
        if sum_weights == 0:
            # If no SCUs assigned, keep original centroid
            original_row = salesman_df[salesman_df["Salesman"] == salesman].iloc[0]
            updated_salesmen.append({
                "Salesman": salesman,
                "lat": original_row["lat"],
                "long": original_row["long"],
                "avg_sales": original_row.get("avg_sales", 0),
                "avg_workload": original_row.get("avg_workload", 0)
            })
            continue

        weighted_lat = (weights * scu_df["Latitude"]).sum() / sum_weights
        weighted_long = (weights * scu_df["Longitude"]).sum() / sum_weights
        weighted_sales = (weights * scu_df["Sales at once"]).sum() / sum_weights
        weighted_workload = (weights * scu_df["workload"]).sum() / sum_weights

        updated_salesmen.append({
            "Salesman": salesman,
            "lat": weighted_lat,
            "long": weighted_long,
            "avg_sales": weighted_sales,
            "avg_workload": weighted_workload
        })
    return pd.DataFrame(updated_salesmen)

def evaluate_hybrid(individual, scu_df, salesman_df, membership_matrix, alpha, beta, gamma):
    total_distance = 0
    total_sales_std = 0
    total_workload_std = 0

    # Create a temporary DataFrame for assignments
    temp_scu_df = scu_df.copy()
    temp_scu_df["assigned_salesman_idx"] = individual

    # Group by assigned salesman to calculate metrics
    for salesman_idx in range(len(salesman_df)):
        assigned_scus = temp_scu_df[temp_scu_df["assigned_salesman_idx"] == salesman_idx]

        if not assigned_scus.empty:
            salesman_loc = (salesman_df.iloc[salesman_idx]["lat"], salesman_df.iloc[salesman_idx]["long"])

            # Calculate distance
            for _, scu_row in assigned_scus.iterrows():
                scu_loc = (scu_row["Latitude"], scu_row["Longitude"])
                total_distance += geodesic(scu_loc, salesman_loc).kilometers

            # Calculate standard deviation of sales and workload
            total_sales_std += assigned_scus["Sales at once"].std() if len(assigned_scus) > 1 else 0
            total_workload_std += assigned_scus["workload"].std() if len(assigned_scus) > 1 else 0

    # Incorporate FCM membership (higher membership = better)
    membership_penalty = 0
    for i, s_index in enumerate(individual):
        if i < membership_matrix.shape[0] and s_index < membership_matrix.shape[1]:
            membership_penalty += (1 - membership_matrix.iloc[i, s_index])
        else:
            membership_penalty += 1 # Max penalty if membership is unknown

    # Normalize components
    norm_distance = total_distance / (len(scu_df) * 1000) 
    norm_sales_std = total_sales_std / (scu_df["Sales at once"].max() or 1) 
    norm_workload_std = total_workload_std / (scu_df["workload"].max() or 1) 

    fitness = alpha * norm_distance + beta * norm_sales_std + gamma * norm_workload_std + 0.1 * membership_penalty
    return (fitness,)

def run_fuzzy_genetic_combined(scu_df, salesman_df, alpha=0.6, beta=0.2, gamma=0.2, m=2,
                               pop_size=100, n_gen=50, cxpb=0.7, mutpb=0.2):
    scu_df = scu_df.copy()
    salesman_df = salesman_df.copy()

    # Ensure numeric types
    for col in ["Latitude", "Longitude", "Sales at once", "workload"]:
        if scu_df[col].dtype == object:
            scu_df[col] = scu_df[col].astype(str).str.replace("٫", ".").astype(float)
    for col in ["lat", "long"]:
        if salesman_df[col].dtype == object:
            salesman_df[col] = salesman_df[col].astype(str).str.replace("٫", ".").astype(float)

    scu_ids = scu_df["SCU_ID"].unique()
    salesmen = salesman_df["Salesman"].unique()
    num_scu = len(scu_df)
    num_salesmen = len(salesman_df)

    # Initial FCM step to get membership matrix
    if "salesman" not in scu_df.columns:
        scu_df["salesman"] = np.random.choice(salesmen, size=len(scu_df))

    geo_df, sales_df_raw, workload_df_raw = calculate_raw_differences(scu_df, salesman_df)
    norm_geo, norm_sales, norm_workload = normalize_diff_matrices(geo_df, sales_df_raw, workload_df_raw)
    distance_matrix_fcm = calculate_custom_distance_matrix(norm_geo, norm_sales, norm_workload, alpha, beta, gamma)
    membership_matrix = calculate_membership_matrix(distance_matrix_fcm, m)

    toolbox = base.Toolbox()
    toolbox.register("attr_salesman", random.randint, 0, num_salesmen - 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                    toolbox.attr_salesman, n=num_scu)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("evaluate", evaluate_hybrid, scu_df=scu_df, salesman_df=salesman_df,
                    membership_matrix=membership_matrix, alpha=alpha, beta=beta, gamma=gamma)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutUniformInt, low=0, up=num_salesmen-1, indpb=mutpb)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)

    for gen in range(n_gen):
        offspring = algorithms.varAnd(pop, toolbox, cxpb=cxpb, mutpb=mutpb)
        fitnesses = list(map(toolbox.evaluate, offspring))
        for ind, fit in zip(offspring, fitnesses):
            ind.fitness.values = fit
        pop[:] = toolbox.select(offspring, k=len(pop))
        hof.update(pop)

        # Update FCM components based on best GA solution
        best_solution_ga = hof[0]
        temp_scu_df = scu_df.copy()
        temp_scu_df["salesman"] = [salesmen[i] for i in best_solution_ga]

        geo_df, sales_df_raw, workload_df_raw = calculate_raw_differences(temp_scu_df, salesman_df)
        norm_geo, norm_sales, norm_workload = normalize_diff_matrices(geo_df, sales_df_raw, workload_df_raw)
        distance_matrix_fcm = calculate_custom_distance_matrix(norm_geo, norm_sales, norm_workload, alpha, beta, gamma)
        membership_matrix = calculate_membership_matrix(distance_matrix_fcm, m)
        
        # Re-register evaluate with updated membership_matrix
        toolbox.register("evaluate", evaluate_hybrid, scu_df=scu_df, salesman_df=salesman_df,
                        membership_matrix=membership_matrix, alpha=alpha, beta=beta, gamma=gamma)

    final_solution = hof[0]
    updated_scu_df = scu_df.copy()
    salesman_names = salesman_df["Salesman"].tolist()
    updated_scu_df["salesman"] = [salesman_names[idx] for idx in final_solution]

    # Calculate Distance_to_Assigned_Salesman for the final_scu_df
    updated_scu_df["Distance_to_Assigned_Salesman"] = updated_scu_df.apply(
        lambda row: geodesic(
            (row["Latitude"], row["Longitude"]),
            (salesman_df[salesman_df["Salesman"] == row["salesman"]].iloc[0]["lat"],
             salesman_df[salesman_df["Salesman"] == row["salesman"]].iloc[0]["long"])
        ).kilometers, axis=1
    )

    # Calculate summary statistics for return
    avg_scu_per_salesman = updated_scu_df["salesman"].value_counts().mean()
    avg_workload = updated_scu_df.groupby("salesman")["workload"].sum().mean()
    avg_distance = updated_scu_df["Distance_to_Assigned_Salesman"].mean()
    objective_function_value = hof[0].fitness.values[0]

    return {
        "final_df": updated_scu_df,
        "salesman_df": salesman_df,
        "avg_scu_per_salesman": avg_scu_per_salesman,
        "avg_workload": avg_workload,
        "avg_distance": avg_distance,
        "objective_function": objective_function_value,
        "plots": {}
    }

