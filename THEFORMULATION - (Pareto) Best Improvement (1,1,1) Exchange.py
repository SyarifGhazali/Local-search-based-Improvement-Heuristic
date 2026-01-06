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
w       = 6835                    #Average Kerb weight of a Heavy Duty Truck (kg) = (7.534 tonne) #(GVW : 25 tonne = 22679.6 kg)
    
xi      = 1                       #Fuel-to-air ratio (3.39 amu air needed to burn 1 amu fuel) KIV

psi     = 1                       #Conversion factor diesel g/s to litre/s (1litre diesel= 850 g diesel) KIV

kappa   = 44                      #Heating value of a typical diesel fuel (kJ/g)

eta     = 0.9                     #Efficiency parameter for diesel engine
etatf   = 0.4                     #Vehicle drive train efficiency

k       = 0.2                     #Engine friction factor (kJ/rev/l)
N       = 43.33                   #Engine speed (rev/s)
V       = 7.545                   #Engine displacement (l)
g       = 9.81                    #Gravitational acceleration (m/s^2)
Cr      = 0.03                    #Coefficient of the rolling resistance
Cd      = 0.6                     #Coefficient of the aerodynamic drag
rho     = 1.2041                  #Air density(kg/m^3) at 20 Celcius
v       = 16.94
A       = 6.607                   #Vehicle frontal surface area(m^2)
theta   = 0                       #Road gradient (rad)
tau     = 0                       #Acceleration (m/s^2)
lbda    = xi/(kappa*psi)                                                               
beta    = 0.5*Cd*rho*A
gamma   = 1/(1000*eta*etatf)
a       = tau+g*math.sin(theta)+g*Cr*math.cos(theta)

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
            totalload    += demands[route[j]]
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
            #print(nearest_node)
            #nearest_node           = random.choice(list(remaining_nodes))
            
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

def emission_gain(distant,load,lf):
    emit = 3.1564 * lbda * (k * N * V + w * gamma * a * v + lf * gamma * a \
           * (load) * v + beta * gamma * v**3) * \
          (distant*1000)/v
    return (emit)
    
def emission_gain1(distant,load,lf):
    emit = 3.1564 * lbda * ( lf * gamma * a \
           * (load) * v ) * \
          (distant*1000)/v
    return (emit)

def comb4long_emission(distances,demands,tour,lf,load):
    emit = 0
    for i in range(len(tour)-1):
        emit += 3.1564 * lbda * (lf * gamma * a \
           * (load) * v) * \
          ((distances[tour[i]][tour[i+1]])*1000)/v
    return (emit)

def flowload(init_solution, demands):
    demand_flow     = []
    for i, route in enumerate(init_solution):
        total_capacity  = 0
        for j in range(len(route)-1):
            total_capacity += demands[route[j]]
            demand_flow.append(total_capacity)
    return (demand_flow)
    
def long_emission(distances,demands,inv_tour,lf):
    emit = 0
    total_load = sum(demands[inv_tour])
    current_load = 0
    for i in range(len(inv_tour)-1):
        current_load +=  demands[inv_tour[i]]
        emit += 3.1564 * lbda * (lf * gamma * a \
           * (current_load-(total_load-current_load)) * v) * \
          (distances[inv_tour[i]][inv_tour[i+1]]*1000)/v
    return (emit)

def exchange111(nsolution,weightage,lf,distances,demands,cap):
    distance_list = []
    emission_list = []
    improv_cost   = []
    iter_cost = []
    ems_factor = []
    endDistanceCost = []
    endEmissionCost = []
    timet = []
    rev_count = []   
    for w in weightage:
        print('')
        print(f'Current weightage : {w}')
        solution = copy.deepcopy(nsolution)
        print(f'Number of Route: {len(solution)}')
        #total_distance = 0
        #total_emission = 0
        weighted_improv_dist = []
        weighted_improv_ems  = []
        weighted_improv_cost = []
        emission_factor = []
        tripTime = []
        count = []
        total_solution_distance = total_distances(solution ,distances)
        total_solution_emission = vehicle_emissions(lf, solution, demands, distances)
        weighted_improv_dist.append(total_solution_distance)
        weighted_improv_ems.append(total_solution_emission) 
        emission_factor.append(total_solution_emission/(0.621371 * total_solution_distance))
        distance_list,emission_list = is_pareto(distance_list,emission_list,total_solution_distance,total_solution_emission)
        original_cost = w * 0.98 * total_solution_distance + (1-w) * 0.000097 * total_solution_emission
        weighted_improv_cost.append(original_cost)
        for trip, route in enumerate(solution):
            print(f'Improving route {trip+1} ....')
            improved = True
            while improved:
                start_time = time.perf_counter()
                load_list = flowload([solution[trip]], demands)
                routet = copy.deepcopy(solution[trip])
                best_weighted_cost = original_cost
                improved = False

                for v1 in range(1,len(solution[trip])-3):
                    
                    for v2 in range(v1+1,len(solution[trip])-2):
                        if v1==v2:
                            continue

                        for v3 in range(v2+1,len(solution[trip])-1):
                           
                            if  v3 == v2 or v1==v3:
                                continue
                            # ijk 
                            elif v2 - v1 == 1 and v3 - v2 != 1:
                                gain = distances[routet[v1-1]][routet[v3]]+\
                                       distances[routet[v3]][routet[v1]]+\
                                       distances[routet[v1]][routet[v2+1]]+\
                                       distances[routet[v3-1]][routet[v2]]+\
                                       distances[routet[v2]][routet[v3+1]]-\
                                      (distances[routet[v1-1]][routet[v1]]+\
                                       distances[routet[v1]][routet[v2]]+\
                                       distances[routet[v2]][routet[v2+1]]+\
                                       distances[routet[v3-1]][routet[v3]]+\
                                       distances[routet[v3]][routet[v3+1]])
                                
                                e_gain = emission_gain(distances[routet[v1-1]][routet[v3]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                         emission_gain(distances[routet[v3]][routet[v1]],load_list[v1-1]+demands[routet[v3]],lf)-\
                                         emission_gain(distances[routet[v1]][routet[v2]],load_list[v1],lf)+\
                                         emission_gain(distances[routet[v1]][routet[v2+1]],load_list[v1]+demands[routet[v3]],lf)-\
                                         emission_gain(distances[routet[v2]][routet[v2+1]],load_list[v2],lf)+\
                                         emission_gain(distances[routet[v3-1]][routet[v2]],load_list[v3-1]+demands[routet[v3]]-demands[routet[v2]],lf)-\
                                         emission_gain(distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)+\
                                         emission_gain(distances[routet[v2]][routet[v3+1]]-distances[routet[v3]][routet[v3+1]],load_list[v3],lf)+\
                                         comb4long_emission(distances,demands,routet[v2+1:v3],lf,demands[routet[v3]]-demands[routet[v2]])
                                         
                                gain1 = distances[routet[v1-1]][routet[v2]]+\
                                        distances[routet[v2]][routet[v3]]+\
                                        distances[routet[v3]][routet[v2+1]]+\
                                        distances[routet[v3-1]][routet[v1]]+\
                                        distances[routet[v1]][routet[v3+1]]-\
                                        (distances[routet[v1-1]][routet[v1]]+\
                                        distances[routet[v1]][routet[v2]]+\
                                        distances[routet[v2]][routet[v2+1]]+\
                                        distances[routet[v3-1]][routet[v3]]+\
                                        distances[routet[v3]][routet[v3+1]])
                                
                                
                                e_gain1 =   emission_gain(distances[routet[v1-1]][routet[v2]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                            emission_gain(distances[routet[v2]][routet[v3]],load_list[v1-1]+demands[routet[v2]],lf)-\
                                            emission_gain(distances[routet[v1]][routet[v2]],load_list[v1],lf)+\
                                            emission_gain(distances[routet[v3]][routet[v2+1]],load_list[v1-1]+demands[routet[v2]]+demands[routet[v3]],lf)-\
                                            emission_gain(distances[routet[v2]][routet[v2+1]],load_list[v2],lf)+\
                                            emission_gain(distances[routet[v3-1]][routet[v1]],load_list[v3]-demands[routet[v1]],lf)-\
                                            emission_gain(distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)+\
                                            emission_gain(distances[routet[v1]][routet[v3+1]]-distances[routet[v3]][routet[v3+1]],load_list[v3],lf)+\
                                            comb4long_emission(distances,demands,routet[v2+1:v3],lf,demands[routet[v3]]-demands[routet[v1]])
                                
                            
                            elif v3 - v2 == 1 and v2 - v1 != 1:
                                gain = distances[routet[v1-1]][routet[v3]]+\
                                       distances[routet[v3]][routet[v1+1]]+\
                                       distances[routet[v2-1]][routet[v1]]+\
                                       distances[routet[v1]][routet[v2]]+\
                                       distances[routet[v2]][routet[v3+1]]-\
                                      (distances[routet[v1-1]][routet[v1]]+\
                                       distances[routet[v1]][routet[v1+1]]+\
                                       distances[routet[v2-1]][routet[v2]]+\
                                       distances[routet[v2]][routet[v3]]+\
                                       distances[routet[v3]][routet[v3+1]])
                                
                                e_gain = emission_gain(distances[routet[v1-1]][routet[v3]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                         emission_gain(distances[routet[v3]][routet[v1+1]],load_list[v1-1]+demands[routet[v3]],lf)-\
                                         emission_gain(distances[routet[v1]][routet[v1+1]],load_list[v1],lf)+\
                                         emission_gain(distances[routet[v2-1]][routet[v1]],load_list[v2-1]+demands[routet[v3]]-demands[routet[v1]],lf)-\
                                         emission_gain(distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                         emission_gain(distances[routet[v1]][routet[v2]],load_list[v2-1]+demands[routet[v3]],lf)-\
                                         emission_gain(distances[routet[v2]][routet[v3]],load_list[v2],lf)+\
                                         emission_gain(distances[routet[v2]][routet[v3+1]]-distances[routet[v3]][routet[v3+1]],load_list[v3],lf)+\
                                         comb4long_emission(distances,demands,routet[v1+1:v2],lf,demands[routet[v3]]-demands[routet[v1]])
                                
                                gain1 = distances[routet[v1-1]][routet[v2]]+\
                                       distances[routet[v2]][routet[v1+1]]+\
                                       distances[routet[v2-1]][routet[v3]]+\
                                       distances[routet[v3]][routet[v1]]+\
                                       distances[routet[v1]][routet[v3+1]]-\
                                      (distances[routet[v1-1]][routet[v1]]+\
                                       distances[routet[v1]][routet[v1+1]]+\
                                       distances[routet[v2-1]][routet[v2]]+\
                                       distances[routet[v2]][routet[v3]]+\
                                       distances[routet[v3]][routet[v3+1]])
                                
                                e_gain1 = emission_gain(distances[routet[v1-1]][routet[v2]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                         emission_gain(distances[routet[v2]][routet[v1+1]],load_list[v1-1]+demands[routet[v2]],lf)-\
                                         emission_gain(distances[routet[v1]][routet[v1+1]],load_list[v1],lf)+\
                                         emission_gain(distances[routet[v2-1]][routet[v3]],load_list[v2]-demands[routet[v1]],lf)-\
                                         emission_gain(distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                         emission_gain(distances[routet[v3]][routet[v1]],load_list[v2]-demands[routet[v1]]+demands[routet[v3]],lf)-\
                                         emission_gain(distances[routet[v2]][routet[v3]],load_list[v2],lf)+\
                                         emission_gain(distances[routet[v1]][routet[v3+1]]-distances[routet[v3]][routet[v3+1]],load_list[v3],lf)+\
                                         comb4long_emission(distances,demands,routet[v1+1:v2],lf,demands[routet[v2]]-demands[routet[v1]])
                                    
                            
                            elif v3 - v2 == 1 and v2 - v1 == 1:
                                gain = distances[routet[v1-1]][routet[v3]]+\
                                       distances[routet[v3]][routet[v1]]+\
                                       distances[routet[v2]][routet[v3+1]]-\
                                      (distances[routet[v1]][routet[v1-1]]+\
                                       distances[routet[v2]][routet[v3]]+\
                                       distances[routet[v3]][routet[v3+1]])
                                
                                e_gain = emission_gain(distances[routet[v1-1]][routet[v3]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf) + \
                                         emission_gain(distances[routet[v3]][routet[v1]],load_list[v1-1]+demands[routet[v3]],lf) + \
                                         emission_gain1(distances[routet[v1]][routet[v2]],demands[routet[v3]],lf) - \
                                         emission_gain(distances[routet[v2]][routet[v3]],load_list[v2],lf) + \
                                         emission_gain(distances[routet[v2]][routet[v3+1]]-distances[routet[v3]][routet[v3+1]],load_list[v3],lf)
                                         
                                gain1 = distances[routet[v1-1]][routet[v2]]+\
                                       distances[routet[v3]][routet[v1]]+\
                                       distances[routet[v1]][routet[v3+1]]-\
                                      (distances[routet[v1-1]][routet[v1]]+\
                                       distances[routet[v1]][routet[v2]]+\
                                       distances[routet[v3]][routet[v3+1]])
                                
                                e_gain1 = emission_gain(distances[routet[v1-1]][routet[v2]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf) + \
                                         emission_gain(distances[routet[v3]][routet[v1]],load_list[v1-1]+demands[routet[v2]]+demands[routet[v3]],lf) + \
                                         emission_gain1(distances[routet[v2]][routet[v3]],-demands[routet[v1]],lf) - \
                                         emission_gain(distances[routet[v1]][routet[v2]],load_list[v1],lf) + \
                                         emission_gain(distances[routet[v1]][routet[v3+1]]-distances[routet[v3]][routet[v3+1]],load_list[v3],lf)

                                
                            else:
                                gain  = distances[routet[v1-1]][routet[v3]] +\
                                        distances[routet[v3]][routet[v1+1]]+\
                                        distances[routet[v2-1]][routet[v1]]+\
                                        distances[routet[v1]][routet[v2+1]]+\
                                        distances[routet[v3-1]][routet[v2]]+\
                                        distances[routet[v2]][routet[v3+1]]-\
                                       (distances[routet[v1-1]][routet[v1]]+\
                                        distances[routet[v1]][routet[v1+1]]+\
                                        distances[routet[v2-1]][routet[v2]]+\
                                        distances[routet[v2]][routet[v2+1]]+\
                                        distances[routet[v3-1]][routet[v3]]+\
                                        distances[routet[v3]][routet[v3+1]])
                                
                                e_gain = emission_gain(distances[routet[v1-1]][routet[v3]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                         emission_gain(distances[routet[v3]][routet[v1+1]],load_list[v1-1]+demands[routet[v3]],lf)-\
                                         emission_gain(distances[routet[v1]][routet[v1+1]],load_list[v1-1]+demands[routet[v1]],lf)+\
                                         emission_gain(distances[routet[v2-1]][routet[v1]],load_list[v2-1]+demands[routet[v3]]-demands[routet[v1]],lf)-\
                                         emission_gain(distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                         emission_gain(distances[routet[v1]][routet[v2+1]],load_list[v2]+demands[routet[v3]]-demands[routet[v2]],lf)-\
                                         emission_gain(distances[routet[v2]][routet[v2+1]],load_list[v2],lf)+\
                                         emission_gain(distances[routet[v3-1]][routet[v2]],load_list[v3-1]+demands[routet[v3]]-demands[routet[v2]],lf)-\
                                         emission_gain(distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)+\
                                         emission_gain(distances[routet[v2]][routet[v3+1]]-distances[routet[v3]][routet[v3+1]],load_list[v3],lf)+\
                                         comb4long_emission(distances,demands,routet[v1+1:v2],lf,demands[routet[v3]]-demands[routet[v1]])+\
                                         comb4long_emission(distances,demands,routet[v2+1:v3],lf,demands[routet[v3]]-demands[routet[v2]])
                                         
                                gain1  = distances[routet[v1-1]][routet[v2]] +\
                                        distances[routet[v2]][routet[v1+1]]+\
                                        distances[routet[v2-1]][routet[v3]]+\
                                        distances[routet[v3]][routet[v2+1]]+\
                                        distances[routet[v3-1]][routet[v1]]+\
                                        distances[routet[v1]][routet[v3+1]]-\
                                       (distances[routet[v1-1]][routet[v1]]+\
                                        distances[routet[v1]][routet[v1+1]]+\
                                        distances[routet[v2-1]][routet[v2]]+\
                                        distances[routet[v2]][routet[v2+1]]+\
                                        distances[routet[v3-1]][routet[v3]]+\
                                        distances[routet[v3]][routet[v3+1]])
                                        
                                e_gain1 = emission_gain(distances[routet[v1-1]][routet[v2]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                         emission_gain(distances[routet[v2]][routet[v1+1]],load_list[v1-1]+demands[routet[v2]],lf)-\
                                         emission_gain(distances[routet[v1]][routet[v1+1]],load_list[v1-1]+demands[routet[v1]],lf)+\
                                         emission_gain(distances[routet[v2-1]][routet[v3]],load_list[v2-1]+demands[routet[v2]]-demands[routet[v1]],lf)-\
                                         emission_gain(distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                         emission_gain(distances[routet[v3]][routet[v2+1]],load_list[v2]+demands[routet[v3]]-demands[routet[v1]],lf)-\
                                         emission_gain(distances[routet[v2]][routet[v2+1]],load_list[v2],lf)+\
                                         emission_gain(distances[routet[v3-1]][routet[v1]],load_list[v3-1]+demands[routet[v3]]-demands[routet[v1]],lf)-\
                                         emission_gain(distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)+\
                                         emission_gain(distances[routet[v1]][routet[v3+1]]-distances[routet[v3]][routet[v3+1]],load_list[v3],lf)+\
                                         comb4long_emission(distances,demands,routet[v1+1:v2],lf,demands[routet[v2]]-demands[routet[v1]])+\
                                         comb4long_emission(distances,demands,routet[v2+1:v3],lf,demands[routet[v3]]-demands[routet[v1]])

                            if w*gain+(1-w)*e_gain < w*gain1+(1-w)*e_gain1:
                                combination = "p"
                                dist_cost   = total_solution_distance + (gain)
                                ems_cost    = total_solution_emission + e_gain
                            else:
                                combination = "q"
                                dist_cost   = total_solution_distance + (gain1)
                                ems_cost    = total_solution_emission + e_gain1
                                
                            weighted_cost = w * 0.98 * dist_cost + (1-w) * 0.000097 * ems_cost
                                
                            if dist_cost<total_solution_distance or ems_cost<total_solution_emission:
                                distance_list,emission_list = is_pareto(distance_list,emission_list,dist_cost,ems_cost)
                            
                        
                            if weighted_cost < best_weighted_cost:
                                bestcomb= combination
                                best_v1 = v1
                                best_v2 = v2
                                best_v3 = v3
                                best_dist_cost = dist_cost
                                best_ems_cost = ems_cost
                                best_weighted_cost = weighted_cost
                        
                if best_weighted_cost < original_cost:
                    end_time = time.perf_counter()
                    runtime  = end_time - start_time
                    tripTime.append(runtime)
                    if bestcomb == "p":
                        routet[best_v1], routet[best_v2], routet[best_v3] = routet[best_v3] ,routet[best_v1], routet[best_v2]
                    elif bestcomb == "q":
                        routet[best_v1], routet[best_v2], routet[best_v3] = routet[best_v2] ,routet[best_v3], routet[best_v1]
                        
                    reversedGain = long_emission(distances,demands,routet[::-1],lf)
                    if reversedGain < 0:
                        count.append(1)
                    else:
                        count.append(0)
                    solution[trip]= routet
                    total_solution_distance = best_dist_cost
                    total_solution_emission = best_ems_cost
                    original_cost      = best_weighted_cost
                    weighted_improv_dist.append(total_solution_distance)
                    weighted_improv_ems.append(total_solution_emission)
                    weighted_improv_cost.append(best_weighted_cost)
                    emission_factor.append(total_solution_emission/(0.621371 * total_solution_distance))
                        
                    improved = True
                    #print(solution)
                    #print(best_dist_cost)
                    #print(total_distances(solution,distances))
                    #print(best_ems_cost)
                    #print(vehicle_emissions(lf, solution, demands, distances))
                    #print("")

                    
        endDistanceCost.append(total_solution_distance)
        endEmissionCost.append(total_solution_emission)
        improv_cost.append(list(zip(weighted_improv_dist,weighted_improv_ems)))
        iter_cost.append(weighted_improv_cost)
        timet.append(tripTime) 
        rev_count.append(count)
        ems_factor.append(emission_factor)
    return (zip(distance_list,emission_list), timet, zip(endDistanceCost,endEmissionCost), improv_cost, iter_cost, rev_count,ems_factor)




instance_list= ['Li_21_560','Li_22_600','Li_23_640','Li_24_720','Li_25_760','Li_26_800',\
'Li_27_840','Li_28_880','Li_29_960','Li_30_1040','Li_31_1120','Li_32_1200']

all_solutions = []
computationTime = []
end_solution = []
trendsolution = []
trendcost = []
reved_count = []
emsFactor_list = []

for file_part in instance_list:
    file_path        = fr"E:\Formulated Local Search\Dataset\{file_part}.xlsx"
    df               = pd.read_excel(file_path)
    print(file_part)

    "DEFINING PROBLEM PARAMETERS"

    x                = df.iloc[:, 0].copy().to_numpy()     
    y                = df.iloc[:, 1].copy().to_numpy()
    cap              = df.columns[1]     
    lf               = (22680-w)/cap
    demands          = df.iloc[:, 2].copy().to_numpy()
    num_nodes        = len(x)
    dist_matrix      = euclidean_distance(x,y)
    med_dist         = [np.median(row) for row in dist_matrix]
    co2_rate_matrix  = co2_ems (lf,demands,med_dist)
    median_dist      = np.median(dist_matrix)
    mean_dist        = np.mean(dist_matrix)
    weightage        = 1
                                               
    solution         = nearest_neighbor_algorithm(lf, cap,weightage,  num_nodes, dist_matrix, co2_rate_matrix, demands)

    weightage= [1,0.95,0.9,0.85,0.8,0.75,0.7,0.65,0.6,0.55,0.5,0.45,0.4,0.35,0.3,0.25,0.2,0.15,0.1,0.05,0]
    localsolution = copy.deepcopy(solution)
    revisedsolution, compTime, revEndSolution,solutiontrend, weightedcost,reverseCount, emsFactor = exchange111(localsolution,weightage,lf,dist_matrix, demands,cap)
    all_solutions.append(revisedsolution)
    computationTime.append(compTime)
    end_solution.append(revEndSolution)
    trendsolution.append(solutiontrend)
    trendcost.append(weightedcost)
    reved_count.append(reverseCount)
    emsFactor_list.append(emsFactor)
    
df_all_solutions = pd.DataFrame(all_solutions, index=instance_list).T
df_computationTime = pd.DataFrame(computationTime, index=instance_list).T
df_end_solution = pd.DataFrame(end_solution, index=instance_list).T
df_trendsolution = pd.DataFrame(trendsolution, index=instance_list).T
df_trendcost = pd.DataFrame(trendcost, index=instance_list).T
df_revedcount = pd.DataFrame(reved_count, index=instance_list).T
df_emsFactor_list = pd.DataFrame(emsFactor_list, index=instance_list).T


excel_filename = "THEFORMULATION - (Pareto3) Best Improvement Intra (1,1,1) Exchange.xlsx"
with pd.ExcelWriter(excel_filename) as writer:
    df_all_solutions.to_excel(writer, sheet_name='Reversed Pareto')
    df_computationTime.to_excel(writer, sheet_name='Computation Time')
    df_end_solution.to_excel(writer, sheet_name='End Solution for Every Weight')
    df_trendsolution.to_excel(writer, sheet_name='Improving Solution')
    df_trendcost.to_excel(writer, sheet_name='Weighted Cost')
    df_revedcount.to_excel(writer, sheet_name='Reverse Evaluation')
    df_emsFactor_list.to_excel(writer, sheet_name='Emission Factor')
print(f"DataFrame has been exported to {excel_filename}.")