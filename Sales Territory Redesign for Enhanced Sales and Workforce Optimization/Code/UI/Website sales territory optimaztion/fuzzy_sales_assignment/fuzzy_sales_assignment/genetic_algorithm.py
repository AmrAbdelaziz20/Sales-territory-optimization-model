import pandas as pd
import numpy as np
from geopy.distance import geodesic
import random
from deap import base, creator, tools, algorithms
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import io
import base64

# Ensure creator is only defined once
try:
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)
except RuntimeError:
    pass # Already created

def calculate_objective_function(individual, scu_df, salesman_df, alpha, beta, gamma):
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

    # Normalize components (simple normalization for now, can be improved)
    # These normalization factors should ideally be based on expected ranges or max values
    norm_distance = total_distance / (len(scu_df) * 1000) # Assuming max 1000km per SCU
    norm_sales_std = total_sales_std / (scu_df["Sales at once"].max() or 1) # Normalize by max sales
    norm_workload_std = total_workload_std / (scu_df["workload"].max() or 1) # Normalize by max workload

    objective_value = alpha * norm_distance + beta * norm_sales_std + gamma * norm_workload_std
    return objective_value, # DEAP expects a tuple

def run_genetic_algorithm(scu_df, salesman_df, alpha=0.6, beta=0.2, gamma=0.2,
                          pop_size=100, num_generations=50, mutation_rate=0.05):
    scu_df = scu_df.copy()
    salesman_df = salesman_df.copy()

    # Ensure numeric types
    for col in ["Latitude", "Longitude", "Sales at once", "workload"]:
        if scu_df[col].dtype == object:
            scu_df[col] = scu_df[col].astype(str).str.replace("٫", ".").astype(float)
    for col in ["lat", "long"]:
        if salesman_df[col].dtype == object:
            salesman_df[col] = salesman_df[col].astype(str).str.replace("٫", ".").astype(float)

    num_scu = len(scu_df)
    num_salesmen = len(salesman_df)

    toolbox = base.Toolbox()
    # Attribute generator: generate a random salesman index for each SCU
    toolbox.register("attr_salesman", random.randint, 0, num_salesmen - 1)
    # Individual creator: a list of salesman indices, one for each SCU
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_salesman, n=num_scu)
    # Population creator: a list of individuals
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Operator registering
    toolbox.register("evaluate", calculate_objective_function, scu_df=scu_df, salesman_df=salesman_df, alpha=alpha, beta=beta, gamma=gamma)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutUniformInt, low=0, up=num_salesmen - 1, indpb=mutation_rate)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)

    # Run the genetic algorithm
    algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=num_generations, 
                        halloffame=hof, verbose=False)

    best_individual = hof[0]

    # Assign SCUs based on the best individual
    final_scu_df = scu_df.copy()
    salesman_names = salesman_df["Salesman"].tolist()
    final_scu_df["salesman"] = [salesman_names[idx] for idx in best_individual]

    # Calculate Distance_to_Assigned_Salesman for the final_scu_df
    final_scu_df["Distance_to_Assigned_Salesman"] = final_scu_df.apply(
        lambda row: geodesic(
            (row["Latitude"], row["Longitude"]),
            (salesman_df[salesman_df["Salesman"] == row["salesman"]].iloc[0]["lat"],
             salesman_df[salesman_df["Salesman"] == row["salesman"]].iloc[0]["long"])
        ).kilometers, axis=1
    )

    # Calculate summary statistics
    avg_scu_per_salesman = final_scu_df["salesman"].value_counts().mean()
    avg_workload = final_scu_df.groupby("salesman")["workload"].sum().mean()
    avg_distance = final_scu_df["Distance_to_Assigned_Salesman"].mean()
    objective_function_value = best_individual.fitness.values[0]

    return {
        "final_df": final_scu_df,
        "salesman_df": salesman_df, # Salesman df is not updated in GA, so return original
        "avg_scu_per_salesman": avg_scu_per_salesman,
        "avg_workload": avg_workload,
        "avg_distance": avg_distance,
        "objective_function": objective_function_value,
        "plots": {}
    }

