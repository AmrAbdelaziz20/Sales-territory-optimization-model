
import pandas as pd
import numpy as np
from openpyxl import load_workbook 

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in kilometers

    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi/2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda/2.0)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


file_path = "canalSales Data - Copy.xlsx"  
sales_data = pd.read_excel(file_path, sheet_name="SalesData")
salesmen_data = pd.read_excel(file_path, sheet_name="Salesman")

salesmen_data.rename(columns={'Salesman': 'salesman', 'lat': 'salesman_lat', 'long': 'salesman_lang'}, inplace=True)

merged_data = sales_data.merge(salesmen_data, on="salesman", how="left")

merged_data['distance_km'] = merged_data.apply(
    lambda row: haversine(
        row['salesman_lat'], row['salesman_lang'],
        row['Latitude'], row['Longitude']
    ),
    axis=1
)

with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
    merged_data.to_excel(writer, index=False, sheet_name="Distances")


print("Distance calculation completed and saved to 'salesman_scu_distances.xlsx'.")
