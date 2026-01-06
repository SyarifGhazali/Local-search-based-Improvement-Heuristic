"LOAD BASED NNA (PICKUP)"

#Importing Library 
import time                       #For runtime purpose
import numpy as np                #For numerical construction of array and matrices
import math                       #For mathematical function purpose
import pandas as pd               #For dataframe conversion from excel
import matplotlib.pyplot as plt   #For mapping solution
import copy                       #For duplicate solution
import random


#CMEM EMISSION PARAMETER
w       = 15000                   #Average Kerb weight of a Dump Truck (kg) (Range: 11,793 to 13,608 kg)
xi      = 1                       #Fuel-to-air ratio (3.39 amu air needed to burn 1 amu fuel)
psi     = 1                       #Conversion factor diesel g/s to litre/s (1litre diesel= 850 g diesel)
kappa   = 44                      #Heating value of a typical diesel fuel (kJ/g)
eta     = 0.9                     #Efficiency parameter for diesel engine
etatf   = 0.4                     #Vehicle drive train efficiency
k       = 0.2                     #Engine friction factor (kJ/rev/l)
N       = 33                      #Engine speed (rev/s)
V       = 11                      #Engine displacement (l)
g       = 9.81                    #Gravitational acceleration (m/s^2)
Cr      = 0.012                   #Coefficient of the rolling resistance
Cd      = 0.7                     #Coefficient of the aerodynamic drag
rho     = 1.2041                  #Air density(kg/m^3) at 20 Celcius
A       = 4.6                     #Vehicle frontal surface area(m^2)
v       = 18.16                   #Optimal velocity in minimizing emission (km/h-->m/s)
theta   = 0                       #Road gradient (rad)
tau     = 0                       #Acceleration (m/s^2)
lbda    = xi/(kappa * psi)                                                               
beta    = 0.5 * Cd * rho * A
gamma   = 1/(1000 * eta * etatf)
a       = tau + g * math.sin(theta) + g * Cr * math.cos(theta)

#CO2 emission for best node finding.
def co2_ems(lf, demands,med_dist):
    emission = np.zeros((len(demands),len(demands)))
    for i in range(len(demands)):
        for j in range(len(demands)):
            emission[i][j] = 3.1564 * lbda * (k * N * V + w * gamma * a * v + lf * gamma * a \
                             * (demands[i]+demands[j]) * v + beta * gamma * v**3) * \
                             (med_dist[j]*1000)/v
    return(emission)

#Euclidean Distance matrix for best node finding
def euclidean_distance(x,y):
    distance = np.zeros ((len(x),len(x)))
    for i in range(len(x)):
        for j in range(len(x)):
            distance[i][j] = math.sqrt((x[i]-x[j])**2+(y[i]-y[j])**2)
    return(distance)

#Total CO2 emission of solution
def vehicle_emissions(lf, solution,demands,distances):
    #emit_flow      = []
    route_emission = []        
    for i, route in enumerate(solution): 
        totalload      = 0
        totalems       = 0
        for j in range(len(route)-1):
            totalload    += demands[j]
            totalems     += 3.1564 * lbda * (k * N * V + w * gamma * a * v + \
                            lf * gamma * a * totalload * v + beta * gamma * v**3) * \
                            (distances[route[j]][route[j+1]] * 1000 /v)
        route_emission.append(totalems)
    total_emission = sum(route_emission)
    return(total_emission) 

#Total travel distance of the solution
def total_distances(solution,distances):
    route_distance  = []
    #dists_flow      = []
    for i, route in enumerate(solution):
        total_distance  = 0
        for j in range(len(route)-1):
            #dists_flow.append(distances[route[j]][route[j+1]])
            total_distance += distances[route[j]][route[j+1]]
        route_distance.append(total_distance)
    total_dist      = sum(route_distance)
    return(total_dist)

def total_capacities(init_solution, demands):
    route_capacity  = []
    #demand_flow     = []
    for i, route in enumerate(init_solution):
        total_capacity  = 0
        for j in range(len(route)-1):
            total_capacity += demands[route[j]]
            #demand_flow.append(demands[route[j]])
        route_capacity.append(total_capacity)
    total_capacity  = sum(route_capacity)
    return (route_capacity, total_capacity)

def nearest_neighbor_algorithm(lf,cap, weightage, num_nodes, distances, co2_rate, demands):
    distance        = distances
    distances       = [[float('inf') if element == 0 else element for element in row] for row in distances]
    minid           = [min(row) for row in distances]
    maxid           = [max(value for value in row if value != float('inf')) for row in distances ]
    minie           = [min(row) for row in co2_rate]
    maxie           = [max(row) for row in co2_rate]
    capacity        = cap
    cost=np.zeros((len(distances),len(distances)))
    for i in range(len(distances)):
        cost[i] = weightage * (distance[i] - minid[i]) / (maxid[i] - minid[i]) - \
                  (1 - weightage) * (co2_rate[i] - minie[i]) / (maxie[i] - minie[i])
        
    solution        = []
    remaining_nodes = set(range(1, num_nodes))
    while remaining_nodes:
        current_node       = 0
        route              = [current_node]                                           
        remaining_capacity = 0
        
        while remaining_nodes:
            
            nearest_node           = min(remaining_nodes, key = lambda x: cost[current_node][x])
            
            if capacity >= demands[nearest_node] + remaining_capacity:                                                    
                remaining_capacity   += demands[nearest_node]
                remaining_nodes.remove(nearest_node)
                route.append(nearest_node)                                            
                current_node          = nearest_node                                           
            else:
                route.append(0)                                                       
                solution.append(route)
                break
                
        if not remaining_nodes:
            route.append(0)
            solution.append(route)
            break
        
    return solution

def is_pareto(distance_list, emission_list, cur_dist, cur_ems):
    distance_list.append(cur_dist)
    emission_list.append(cur_ems)
    costs = np.column_stack((distance_list, emission_list))

    i = 0
    while i < len(costs):
        x1, y1 = costs[i]
        is_pareto = True
        j = 0
        while j < len(costs):
            if i != j:
                x2, y2 = costs[j]
                if x2 <= x1 and y2 <= y1:
                    # (x1, y1) is dominated by (x2, y2)
                    distance_list.pop(i)
                    emission_list.pop(i)
                    costs = np.column_stack((distance_list, emission_list))
                    is_pareto = False
                    break
            j += 1
        if is_pareto:
            i += 1
    return (distance_list, emission_list)
    
    
def intra2opt(nsolution,weightage,lf,distances, demands):
    distance_list = []
    emission_list = []
    timet = []
    for w in weightage:
        print(w)
        solution = copy.deepcopy(nsolution)
        tripTime = []
        for trip, route in enumerate(solution):
            improved = True
            
            while improved:
                start_time = time.perf_counter()
                improved = False
                k1 = total_distances([solution[trip]],distances)
                l1 = vehicle_emissions(lf, [solution[trip]], demands, distances)
                best_neighbor_cost = w * 0.632 * k1 + (1-w) * 0.016 * l1
                total_dist = total_distances(solution ,distances)
                total_ems  = vehicle_emissions(lf, solution, demands, distances)
                
                for v1 in range(1,len(solution[trip])-4):                    
                    for v2 in range(v1+2,len(solution[trip])-2):
                        if v2 - v1 == 1:
                            continue
                        for v3 in range(v2+2,len(solution[trip])):
                            if v3 - v2 == 1:
                                continue                                                     
                            routet=[]
                            distancet=np.zeros(7)
                            emissiont=np.zeros(7)
                            cost=np.zeros(7)

                            routet.append(solution[trip][:v1] + solution[trip][v1:v2] + solution[trip][v2:v3][::-1] + solution[trip][v3:])

                            routet.append(solution[trip][:v1] + solution[trip][v1:v2][::-1] + solution[trip][v2:v3] + solution[trip][v3:])

                            routet.append(solution[trip][:v1] + solution[trip][v1:v2][::-1] + solution[trip][v2:v3][::-1] + solution[trip][v3:])

                            routet.append(solution[trip][:v1] + solution[trip][v2:v3] + solution[trip][v1:v2] + solution[trip][v3:])

                            routet.append(solution[trip][:v1] + solution[trip][v2:v3] + solution[trip][v1:v2][::-1] + solution[trip][v3:])

                            routet.append(solution[trip][:v1] + solution[trip][v2:v3][::-1] + solution[trip][v1:v2] + solution[trip][v3:])

                            routet.append(solution[trip][:v1] + solution[trip][v2:v3][::-1] + solution[trip][v1:v2] + solution[trip][v3:])
                            
                            for neighbor in range(len(routet)):
                                distancet[neighbor] = total_distances([routet[neighbor]],distances)
                                emissiont[neighbor] = vehicle_emissions(lf, [routet[neighbor]], demands, distances)
                                cost[neighbor] = w * 0.632 * distancet[neighbor] + (1-w) * 0.016 * emissiont[neighbor]
                            
                            index = np.where(cost == min(cost))[0][0]
                                
                            td = total_dist-k1+distancet[index]
                            te = total_ems-l1+emissiont[index]
                            
                            if distancet[index] < k1 and emissiont[index]< l1:
                                distance_list,emission_list = is_pareto(distance_list,emission_list,td,te)
                                
                            if cost[index] < best_neighbor_cost:
                                best_neighbor = routet[index]
                                best_neighbor_cost = cost[index]
            
                if best_neighbor_cost < w * 0.632 * k1 + (1-w) * 0.016 * l1 :
                    end_time                = time.perf_counter()
                    runtime                 = end_time - start_time
                    tripTime.append(runtime)
                    #print(solution[trip])
                    solution[trip]= best_neighbor
                    improved = True
                break
            
            #print(solution)
            #print(total_distances(solution ,distances),vehicle_emissions(lf,solution, demands, distances))
                
        #print("-"*100)
        timet.append(tripTime)                                      
    return (list(zip(distance_list,emission_list)),timet)
	
instance_list= ['Fisher_44','Fisher_71','Fisher_134','Christofides_21','Christofides_22','Christofides_29',\
'Christofides_32','Christofides_1_50','Christofides_2_75','Christofides_3_100','Christofides_4_150','Christofides_5_199',\
'Christofides_6_50','Christofides_7_75','Christofides_8_100','Christofides_9_150','Christofides_10_199',\
'Christofides_11_120','Christofides_12_100','Christofides_13_120','Christofides_14_100',\
'Golden_1_240','Golden_2_320','Golden_3_400','Golden_4_480','Golden_5_200',\
'Golden_6_280','Golden_7_360','Golden_8_440','Golden_9_255','Golden_10_323',\
'Golden_11_399','Golden_12_483','Golden_13_252','Golden_14_320','Golden_15_396',\
'Golden_16_480','Golden_17_240','Golden_18_300','Golden_19_360','Golden_20_420',\
'Li_21_560','Li_22_600','Li_23_640','Li_24_720','Li_25_760','Li_26_800',\
'Li_27_840','Li_28_880','Li_29_960','Li_30_1040','Li_31_1120','Li_32_1200']

all_solutions = []
computationTime = []

for file_part in instance_list:
    file_path        = fr"C:\Users\Muhammad Syarif\Vehicle Routing Problem\REVISED LOCAL SEARCH\Dataset\{file_part}.xlsx"
    df               = pd.read_excel(file_path)
    print(file_part)

    "DEFINING PROBLEM PARAMETERS"

    x                = df.iloc[:, 0].copy().to_numpy()     
    y                = df.iloc[:, 1].copy().to_numpy()
    cap              = df.columns[1]     
    lf               = w/cap
    demands          = df.iloc[:, 2].copy().to_numpy()
    num_nodes        = len(x)
    dist_matrix      = euclidean_distance(x,y)
    med_dist         = [np.median(row) for row in dist_matrix]
    co2_rate_matrix  = co2_ems (lf,demands,med_dist)
    median_dist      = np.median(dist_matrix)
    mean_dist        = np.mean(dist_matrix)
    weightage        = 1
                                               
    solution         = nearest_neighbor_algorithm(lf, cap,weightage,  num_nodes, dist_matrix, co2_rate_matrix, demands)

    weightage= [1]
    localsolution = copy.deepcopy(solution)
    revisedsolution,compTime = intra2opt(localsolution,weightage,lf,dist_matrix, demands)
    all_solutions.append(revisedsolution)
    computationTime.append(compTime)
    
df_all_solutions = pd.DataFrame(all_solutions, index=instance_list).T
df_computationTime = pd.DataFrame(computationTime, index=instance_list).T
#display(df_all_solutions)

excel_filename = "BRUTESOLUTION - (Pareto) Best Improvement 3Opt.xlsx"
with pd.ExcelWriter(excel_filename) as writer:
    df_all_solutions.to_excel(writer, sheet_name='Reversed Pareto')
    df_computationTime.to_excel(writer, sheet_name='Computation Time')
print(f"DataFrame has been exported to {excel_filename}.")
