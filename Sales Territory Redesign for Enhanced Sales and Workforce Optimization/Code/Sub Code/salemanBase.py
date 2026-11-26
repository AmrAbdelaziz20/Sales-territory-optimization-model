import numpy as np
import pandas as pd


df = pd.read_excel('new data\Great Cairo Sales data - Copy.xlsx')  


data_np = df[['Latitude', 'Longitude', 'salesman']].to_numpy()


def calculate_salesman_bases(data):
    salesmen_ids = np.unique(data[:, 2])  
    bases = []

    for salesman_id in salesmen_ids:
        
        salesman_data = data[data[:, 2] == salesman_id]

        avg_lat = salesman_data[:, 0].mean()
        avg_lon = salesman_data[:, 1].mean()
        
        bases.append([salesman_id, avg_lat, avg_lon])
    
    return np.array(bases)


salesman_bases = calculate_salesman_bases(data_np)

for lat in salesman_bases:
    print(lat[1])

print("-------------------------------")
for lon in salesman_bases:
    print(lon[2])
