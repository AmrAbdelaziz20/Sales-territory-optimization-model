# processor.py
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from matplotlib.backends.backend_agg import FigureCanvasAgg

# ---------- Fuzzy Clustering Core Functions ----------

def haversine(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance between two points on the earth (specified in decimal degrees)"""
    R = 6371  # Earth's radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (np.sin(dlat / 2)**2 +
         np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2)
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def calculate_raw_differences(scu_df, salesman_df):
    """Calculate raw differences between SCUs and salesmen for geo, sales, and workload"""
    geo_diffs = []
    sales_diffs = []
    workload_diffs = []

    for _, salesman in salesman_df.iterrows():
        salesman_id = salesman['Salesman']

        # Calculate average from SCUs that this salesman currently handles
        scu_for_salesman = scu_df[scu_df['salesman'] == salesman_id]
        target_sales = scu_for_salesman['Sales at once'].mean()
        target_workload = scu_for_salesman['workload'].mean()

        geo_col = []
        sales_col = []
        workload_col = []

        for _, scu in scu_df.iterrows():
            geo_dist = geodesic(
                (scu['Latitude'], scu['Longitude']),
                (salesman['lat'], salesman['long'])
            ).kilometers

            geo_col.append(geo_dist)
            sales_col.append(abs(scu['Sales at once'] - target_sales))
            workload_col.append(abs(scu['workload'] - target_workload))

        geo_diffs.append(geo_col)
        sales_diffs.append(sales_col)
        workload_diffs.append(workload_col)

    geo_df = pd.DataFrame(geo_diffs).T
    sales_df = pd.DataFrame(sales_diffs).T
    workload_df = pd.DataFrame(workload_diffs).T

    geo_df.columns = salesman_df['Salesman']
    sales_df.columns = salesman_df['Salesman']
    workload_df.columns = salesman_df['Salesman']

    return geo_df, sales_df, workload_df

def normalize_diff_matrices(geo_df, sales_df, workload_df):
    """Normalize difference matrices using MinMaxScaler"""
    scaler = MinMaxScaler()

    norm_geo = pd.DataFrame(scaler.fit_transform(geo_df), columns=geo_df.columns)
    norm_sales = pd.DataFrame(scaler.fit_transform(sales_df), columns=sales_df.columns)
    norm_workload = pd.DataFrame(scaler.fit_transform(workload_df), columns=workload_df.columns)

    return norm_geo, norm_sales, norm_workload

def calculate_custom_distance_matrix(norm_geo, norm_sales, norm_workload, alpha, beta, gamma):
    """Calculate custom distance matrix with weighted factors"""
    distance_df = alpha * norm_geo**2 + beta * norm_sales**2 + gamma * norm_workload**2
    return np.sqrt(distance_df)

def calculate_membership_matrix(distance_df, m=2):
    """Calculate fuzzy membership matrix"""
    eps = 1e-6
    distance_df = distance_df.replace(0, eps)

    power = 2 / (m - 1)
    membership_matrix = pd.DataFrame(index=distance_df.index, columns=distance_df.columns)

    for i in distance_df.index:
        for j in distance_df.columns:
            denom = sum((distance_df.loc[i, j] / distance_df.loc[i, :])**power)
            membership_matrix.loc[i, j] = 1 / denom

    return membership_matrix

def calculate_objective_function(membership_matrix, distance_matrix, m=2):
    """Calculate the objective function for fuzzy clustering"""
    J = 0
    for i in range(distance_matrix.shape[0]):  # SCUs
        for j in range(distance_matrix.shape[1]):  # Salesmen
            u_ij = membership_matrix.iloc[i, j]
            d_ij = distance_matrix.iloc[i, j]
            J += (u_ij ** m) * (d_ij ** 2)
    return J

def update_salesman_centroids(scu_df, salesman_df, membership_matrix, m=2):
    """Update each salesman's centroid using fuzzy weighted averages"""
    updated_salesmen = []

    for salesman in membership_matrix.columns:
        # Membership values for this salesman (shape = number of SCUs)
        weights = membership_matrix[salesman] ** m
        sum_weights = weights.sum()

        if sum_weights == 0:
            continue  # Avoid division by zero

        # Weighted means using fuzzy weights
        weighted_lat = (weights * scu_df['Latitude']).sum() / sum_weights
        weighted_long = (weights * scu_df['Longitude']).sum() / sum_weights
        weighted_sales = (weights * scu_df['Sales at once']).sum() / sum_weights
        weighted_workload = (weights * scu_df['workload']).sum() / sum_weights

        updated_salesmen.append({
            'Salesman': salesman,
            'lat': weighted_lat,
            'long': weighted_long,
            'avg_sales': weighted_sales,
            'avg_workload': weighted_workload
        })
    return pd.DataFrame(updated_salesmen)

def balanced_defuzzify_assignments(scu_df, salesman_df, membership_matrix, max_iterations=10, tolerance=1e-4):
    """Balanced defuzzification with quota-based assignment"""
    updated_df = scu_df.copy()
    prev_assignments = None

    for iteration in range(max_iterations):
        updated_df['salesman'] = None
        updated_df['Distance_to_Assigned_Salesman'] = None  # Clear the column each iteration
        num_salesmen = len(membership_matrix.columns)
        total_scus = len(scu_df)
        avg_quota = total_scus // num_salesmen
        extra = total_scus % num_salesmen

        salesman_quota = {s: avg_quota + (1 if i < extra else 0) for i, s in enumerate(membership_matrix.columns)}
        assigned_counts = {s: 0 for s in membership_matrix.columns}

        scu_confidence = membership_matrix.max(axis=1)
        scu_sorted = scu_confidence.sort_values(ascending=False).index

        for scu_id in scu_sorted:
            scu_lat = updated_df.loc[scu_id, 'Latitude']
            scu_lon = updated_df.loc[scu_id, 'Longitude']

            scores = []
            for salesman in membership_matrix.columns:
                if assigned_counts[salesman] < salesman_quota[salesman]:
                    membership_score = membership_matrix.loc[scu_id, salesman]
                    
                    # Get salesman location
                    salesman_row = salesman_df[salesman_df['Salesman'] == salesman].iloc[0]
                    distance = geodesic((scu_lat, scu_lon), (salesman_row['lat'], salesman_row['long'])).kilometers
                    
                    # Combined score (higher membership, lower distance is better)
                    combined_score = membership_score / (1 + distance * 0.01)  # Small distance penalty
                    scores.append((combined_score, salesman))

            if scores:
                scores.sort(reverse=True)
                best_salesman = scores[0][1]
                updated_df.loc[scu_id, 'salesman'] = best_salesman
                assigned_counts[best_salesman] += 1

                # Calculate distance to assigned salesman
                salesman_row = salesman_df[salesman_df['Salesman'] == best_salesman].iloc[0]
                distance = geodesic((scu_lat, scu_lon), (salesman_row['lat'], salesman_row['long'])).kilometers
                updated_df.loc[scu_id, 'Distance_to_Assigned_Salesman'] = distance

        # Check for convergence
        current_assignments = updated_df['salesman'].values
        if prev_assignments is not None:
            changes = np.sum(current_assignments != prev_assignments)
            if changes / len(current_assignments) < tolerance:
                break

        prev_assignments = current_assignments.copy()

        # Update salesman centroids for next iteration
        centroid_df = updated_df.groupby('salesman')[['Latitude', 'Longitude']].mean().reset_index()
        for _, row in centroid_df.iterrows():
            salesman_df.loc[salesman_df['Salesman'] == row['salesman'], ['lat', 'long']] = row['Latitude'], row['Longitude']

    return updated_df, salesman_df

# ---------- Plotting Functions ----------

def plot_sales_territories_with_lines(sales_df, salesman_df, title="Sales Territories with SCU Assignments"):
    """Generate sales territory plot with SCU assignments and return as base64 image"""
    plt.figure(figsize=(14, 10))
    unique_salesmen = sales_df['salesman'].unique()
    colors = plt.cm.get_cmap('tab20', len(unique_salesmen))

    for idx, salesman_id in enumerate(unique_salesmen):
        scu_points = sales_df[sales_df['salesman'] == salesman_id]
        salesman_row = salesman_df[salesman_df['Salesman'] == salesman_id].iloc[0]

        # Plot SCU points for each salesman
        plt.scatter(scu_points['Longitude'], scu_points['Latitude'],
                    color=colors(idx), alpha=0.7, s=60, label=f'Salesman {salesman_id}')

        # Draw connection lines between each SCU and center
        for _, scu_row in scu_points.iterrows():
            plt.plot([scu_row['Longitude'], salesman_row['long']],
                     [scu_row['Latitude'], salesman_row['lat']],
                     color=colors(idx), alpha=0.5, linewidth=1)

    # Plot salesman centers (in black)
    plt.scatter(salesman_df['long'], salesman_df['lat'],
                c='black', marker='X', s=180, label='Salesmen Centers')

    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title(title)
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # Expand axes
    plt.xlim(sales_df['Longitude'].min() - 0.01, sales_df['Longitude'].max() + 0.01)
    plt.ylim(sales_df['Latitude'].min() - 0.01, sales_df['Latitude'].max() + 0.01)

    plt.tight_layout()
    
    # Convert plot to base64 string
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return image_base64

def plot_assignment_distribution(assignment_counts, title="Assignment Distribution"):
    """Generate assignment distribution bar chart and return as base64 image"""
    plt.figure(figsize=(10, 6))
    
    salesmen = list(assignment_counts.keys())
    counts = list(assignment_counts.values())
    
    bars = plt.bar(salesmen, counts, color='skyblue', alpha=0.7)
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.xlabel('Salesman')
    plt.ylabel('Number of SCUs')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Add average line
    avg_count = np.mean(counts)
    plt.axhline(y=avg_count, color='red', linestyle='--', alpha=0.7, 
                label=f'Average: {avg_count:.1f}')
    plt.legend()
    
    plt.tight_layout()
    
    # Convert plot to base64 string
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return image_base64

def plot_distance_distribution(final_df, title="Distance Distribution"):
    """Generate distance distribution histogram and return as base64 image"""
    plt.figure(figsize=(10, 6))
    
    distances = final_df['Distance_to_Assigned_Salesman'].dropna()
    
    plt.hist(distances, bins=20, color='lightgreen', alpha=0.7, edgecolor='black')
    plt.axvline(distances.mean(), color='red', linestyle='--', 
                label=f'Mean: {distances.mean():.2f} km')
    plt.axvline(distances.median(), color='orange', linestyle='--', 
                label=f'Median: {distances.median():.2f} km')
    
    plt.xlabel('Distance to Assigned Salesman (km)')
    plt.ylabel('Frequency')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    
    # Convert plot to base64 string
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return image_base64

def plot_comparison_bars(before_series, after_series, title, ylabel):
    """Generate comparison bar chart (before vs after) and return as base64 image"""
    labels = before_series.index.astype(str)
    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(14, 6))
    plt.bar(x - width/2, before_series.values, width, label='Before', alpha=0.7)
    plt.bar(x + width/2, after_series.values, width, label='After', alpha=0.7)

    plt.xlabel('Salesman')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(x, labels, rotation=45)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Convert plot to base64 string
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return image_base64

def plot_workload_line_comparison(before_workload, after_workload, title="Workload Distribution Per Salesman (Before vs After)"):
    """Generate workload line comparison plot and return as base64 image"""
    plt.figure(figsize=(10, 5))
    plt.plot(before_workload.values, label='Before', marker='o', linewidth=2)
    plt.plot(after_workload.values, label='After', marker='x', linewidth=2)
    plt.title(title)
    plt.xlabel("Salesman Index")
    plt.ylabel("Total Workload")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Convert plot to base64 string
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return image_base64

def generate_all_plots(final_df, salesman_df, assignment_counts, original_df=None):
    """Generate all plots and return as a dictionary"""
    plots = {}
    
    try:
        # Territory plot
        plots['territory'] = {
            'title': 'Sales Territories with SCU Assignments',
            'image': plot_sales_territories_with_lines(final_df, salesman_df)
        }
    except Exception as e:
        print(f"Error generating territory plot: {e}")
    
    try:
        # Assignment distribution plot
        plots['distribution'] = {
            'title': 'Assignment Distribution',
            'image': plot_assignment_distribution(assignment_counts)
        }
    except Exception as e:
        print(f"Error generating distribution plot: {e}")
    
    try:
        # Distance distribution plot
        plots['distances'] = {
            'title': 'Distance Distribution',
            'image': plot_distance_distribution(final_df)
        }
    except Exception as e:
        print(f"Error generating distance plot: {e}")
    
    # Generate comparison plots if original data is provided
    if original_df is not None:
        try:
            # Distance comparison
            before_distance = original_df.groupby('salesman')['Distance_to_Assigned_Salesman'].sum()
            after_distance = final_df.groupby('salesman')['Distance_to_Assigned_Salesman'].sum()
            plots['distance_comparison'] = {
                'title': 'Total Distance to Assigned Salesman (Before vs After)',
                'image': plot_comparison_bars(before_distance, after_distance, 
                                            "Total Distance to Assigned Salesman", "Distance (km)")
            }
        except Exception as e:
            print(f"Error generating distance comparison plot: {e}")
        
        try:
            # Workload comparison
            before_workload = original_df.groupby('salesman')['workload'].sum()
            after_workload = final_df.groupby('salesman')['workload'].sum()
            plots['workload_comparison'] = {
                'title': 'Total Workload Assigned to Each Salesman (Before vs After)',
                'image': plot_comparison_bars(before_workload, after_workload, 
                                            "Total Workload Assigned to Each Salesman", "Workload")
            }
        except Exception as e:
            print(f"Error generating workload comparison plot: {e}")
        
        try:
            # Sales count comparison
            before_sales_count = original_df['salesman'].value_counts().sort_index()
            after_sales_count = final_df['salesman'].value_counts().sort_index()
            plots['sales_count_comparison'] = {
                'title': 'SCUs Assigned per Salesman (Before vs After)',
                'image': plot_comparison_bars(before_sales_count, after_sales_count, 
                                            "SCUs Assigned per Salesman", "SCU Count")
            }
        except Exception as e:
            print(f"Error generating sales count comparison plot: {e}")
        
        try:
            # Workload line comparison
            before_workload = original_df.groupby('salesman')['workload'].sum()
            after_workload = final_df.groupby('salesman')['workload'].sum()
            plots['workload_line_comparison'] = {
                'title': 'Workload Distribution Per Salesman (Before vs After)',
                'image': plot_workload_line_comparison(before_workload, after_workload)
            }
        except Exception as e:
            print(f"Error generating workload line comparison plot: {e}")
    
    return plots

def run_fuzzy_assignment(scu_df, salesman_df, alpha=0.6, beta=0.2, gamma=0.2, m=2, max_iterations=50, tolerance=1e-4):
    """Main function to run the complete fuzzy assignment process"""
    
    # Data preprocessing - handle Arabic decimal separators
    scu_df = scu_df.copy()
    salesman_df = salesman_df.copy()
    
    # Convert coordinates and numeric fields
    scu_df['Latitude'] = scu_df['Latitude'].astype(str).str.replace('٫', '.').astype(float)
    scu_df['Longitude'] = scu_df['Longitude'].astype(str).str.replace('٫', '.').astype(float)
    scu_df['Sales at once'] = scu_df['Sales at once'].astype(float)
    scu_df['workload'] = scu_df['workload'].astype(float)

    salesman_df['lat'] = salesman_df['lat'].astype(str).str.replace('٫', '.').astype(float)
    salesman_df['long'] = salesman_df['long'].astype(str).str.replace('٫', '.').astype(float)
    
    # Initialize membership matrix
    rows = len(scu_df)
    cols = len(salesman_df)
    membership_matrix = np.zeros((rows, cols))
    
    # Fuzzy C-means iterations
    for iteration in range(max_iterations):
        # Calculate differences
        geo_df, sales_df, workload_df = calculate_raw_differences(scu_df, salesman_df)
        
        # Normalize differences
        norm_geo, norm_sales, norm_workload = normalize_diff_matrices(geo_df, sales_df, workload_df)
        
        # Calculate distance matrix
        distance_matrix = calculate_custom_distance_matrix(norm_geo, norm_sales, norm_workload, alpha, beta, gamma)
        
        # Calculate membership matrix
        new_membership_matrix = calculate_membership_matrix(distance_matrix, m)
        
        # Check for convergence
        if iteration > 0:
            change = np.abs(new_membership_matrix.values - membership_matrix).max()
            if change < tolerance:
                break
        
        membership_matrix = new_membership_matrix.values
        
        # Update salesman centroids
        salesman_df = update_salesman_centroids(scu_df, salesman_df, new_membership_matrix, m)
    
    # Final assignment with balancing
    final_scu_df, final_salesman_df = balanced_defuzzify_assignments(scu_df, salesman_df, new_membership_matrix)
    
    # Calculate summary statistics
    avg_scu_per_salesman = len(final_scu_df) / len(final_salesman_df)
    avg_workload = final_scu_df['workload'].mean()
    avg_distance = final_scu_df['Distance_to_Assigned_Salesman'].mean()
    assignment_counts = final_scu_df['salesman'].value_counts().to_dict()
    
    # Generate plots (including comparison plots with original data)
    plots = generate_all_plots(final_scu_df, final_salesman_df, assignment_counts, original_df=scu_df)
    
    return {
        "final_df": final_scu_df,
        "salesman_df": final_salesman_df,
        "membership_matrix": new_membership_matrix,
        "avg_scu_per_salesman": avg_scu_per_salesman,
        "avg_workload": avg_workload,
        "avg_distance": avg_distance,
        "objective_function": calculate_objective_function(new_membership_matrix, distance_matrix, m),
        "plots": plots
    }

