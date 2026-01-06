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

def comb4long_emission(distances,demands,tour,lf,load):
    emit = 0
    for i in range(len(tour)-1):
        emit += 3.1564 * lbda * (lf * gamma * a \
           * (-load) * v) * \
          ((distances[tour[i]][tour[i+1]])*1000)/v
    return (emit)

def comb5long_emission(distances,demands,inv_tour,prior_load,lf):
    emit = 0
    total_load = sum(demands[inv_tour])
    current_load = 0
    for i in range(len(inv_tour)-1):
        current_load +=  demands[inv_tour[i]]
        emit += 3.1564 * lbda * (lf * gamma * a \
           * (current_load-(prior_load+total_load-current_load)) * v) * \
          (distances[inv_tour[i]][inv_tour[i+1]]*1000)/v
    return (emit)

def comb6long_emission(distances,demands,inv_tour,prior_load,lf):
    emit = 0
    total_load = sum(demands[inv_tour])
    for i in range(len(inv_tour)-1):
        current_total_load = sum(demands[inv_tour[:i+1]])
        emit += 3.1564 * lbda * (lf * gamma * a \
           * (current_total_load+prior_load-(total_load-current_total_load)) * v) * \
          (distances[inv_tour[i]][inv_tour[i+1]]*1000)/v
    return (emit)

def flowload(init_solution, demands):
    demand_flow     = []
    for i, route in enumerate(init_solution):
        total_capacity  = 0
        for j in range(len(route)-1):
            total_capacity += demands[route[j]]
            demand_flow.append(total_capacity)
    return (demand_flow)

def intra3opt(nsolution,weightage,lf,distances,demands,cap):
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
        for trip, route in enumerate(solution):
            print(f'Improving route {trip+1} ....')
            improved = True
            total_solution_distance = total_distances(solution ,distances)
            total_solution_emission = vehicle_emissions(lf, solution, demands, distances)
            weighted_improv_dist.append(total_solution_distance)
            weighted_improv_ems.append(total_solution_emission) 
            emission_factor.append(total_solution_emission/(0.621371 * total_solution_distance))
            distance_list,emission_list = is_pareto(distance_list,emission_list,total_solution_distance,total_solution_emission)
            original_distance_cost = total_distances([solution[trip]],distances)
            original_emission_cost = vehicle_emissions(lf, [solution[trip]], demands, distances)
            original_cost = w * 0.98 * original_distance_cost + (1-w) * 0.000097 * original_emission_cost
            weighted_improv_cost.append(w * 0.98 * total_solution_distance + (1-w) * 0.000097 * total_solution_emission)
            
            while improved:
                start_time = time.perf_counter()
                load_list = flowload([solution[trip]], demands)
                routet = copy.deepcopy(solution[trip])
                improved = False
                total_dist = total_solution_distance - original_distance_cost
                total_ems  = total_solution_emission - original_emission_cost
                
                for v1 in range(1,len(solution[trip])-4):
                    if improved:
                        break   
                    
                    for v2 in range(v1+2,len(solution[trip])-2):
                        if improved:
                            break
                        
                        if v2 - v1 == 1:
                            continue
                        
                        for v3 in range(v2+2,len(solution[trip])):
                            routet = copy.deepcopy(solution[trip])
                            
                            if v3 - v2 == 1:
                                continue
                                
                            distance_cost      = np.zeros(7)
                            emission_cost      = np.zeros(7)
                            weighted_cost      = np.zeros(7)
                            
                            #___Combination 1____#
                            distance_cost[0] = distances[routet[v1-1]][routet[v2-1]]+\
                                               distances[routet[v1]][routet[v2]]-\
                                              (distances[routet[v1-1]][routet[v1]]+\
                                               distances[routet[v2-1]][routet[v2]])
                            
                            emission_cost[0]  = emission_gain(distances[routet[v1-1]][routet[v2-1]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                                long_emission(distances,demands,routet[v1:v2][::-1],lf)+\
                                                emission_gain(distances[routet[v1]][routet[v2]]-distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)
                            #print(original_emission_cost + emission_cost[0])
                            #print(vehicle_emissions(lf, [solution[trip][:v1] + solution[trip][v1:v2][::-1] + solution[trip][v2:]], demands, distances))
                            
                            #___Combination 2____#
                            distance_cost[1] = distances[routet[v2-1]][routet[v3-1]]+\
                                               distances[routet[v2]][routet[v3]]-\
                                              (distances[routet[v2-1]][routet[v2]]+\
                                               distances[routet[v3-1]][routet[v3]])
                            
                            emission_cost[1]  = emission_gain(distances[routet[v2-1]][routet[v3-1]]-distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                                long_emission(distances,demands,routet[v2:v3][::-1],lf)+\
                                                emission_gain(distances[routet[v2]][routet[v3]]-distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)
                            #print(original_emission_cost + emission_cost[1])
                            #print(vehicle_emissions(lf, [solution[trip][:v2] + solution[trip][v2:v3][::-1] + solution[trip][v3:]], demands, distances))
                            
                            #____Combination 3____#
                            distance_cost[2] = distances[routet[v1-1]][routet[v2-1]]+\
                                               distances[routet[v1]][routet[v3-1]]+\
                                               distances[routet[v2]][routet[v3]]-\
                                              (distances[routet[v1-1]][routet[v1]]+\
                                               distances[routet[v2-1]][routet[v2]]+\
                                               distances[routet[v3-1]][routet[v3]])
                            
                            emission_cost[2]  = emission_gain(distances[routet[v1-1]][routet[v2-1]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                                long_emission(distances,demands,routet[v1:v2][::-1],lf)+\
                                                emission_gain(distances[routet[v1]][routet[v3-1]]-distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                                long_emission(distances,demands,routet[v2:v3][::-1],lf)+\
                                                emission_gain(distances[routet[v2]][routet[v3]]-distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)
                            #print(original_emission_cost + emission_cost[2])
                            #print(vehicle_emissions(lf, [solution[trip][:v1] + solution[trip][v1:v2][::-1] + solution[trip][v2:v3][::-1] +solution[trip][v3:]], demands, distances))
                            
                            
                            #____Combination 4____#
                            distance_cost[3] = distances[routet[v1-1]][routet[v2]]+\
                                               distances[routet[v3-1]][routet[v1]]+\
                                               distances[routet[v2-1]][routet[v3]]-\
                                              (distances[routet[v1-1]][routet[v1]]+\
                                               distances[routet[v2-1]][routet[v2]]+\
                                               distances[routet[v3-1]][routet[v3]])
 
                            emission_cost[3]  = emission_gain(distances[routet[v1-1]][routet[v2]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                                comb4long_emission(distances,demands,routet[v2:v3],lf, sum(demands[routet[v1:v2]]))+\
                                                emission_gain(distances[routet[v3-1]][routet[v1]],load_list[v1-1]+load_list[v3-1]-load_list[v2-1],lf)-\
                                                emission_gain(distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                                comb4long_emission(distances,demands,routet[v1:v2],lf,-(load_list[v3-1]-load_list[v2-1]))+\
                                                emission_gain(distances[routet[v2-1]][routet[v3]]-distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)
                            #print(original_emission_cost + emission_cost[3])
                            #print(vehicle_emissions(lf, [solution[trip][:v1] + solution[trip][v2:v3] + solution[trip][v1:v2] + solution[trip][v3:]], demands, distances))
        
                            
                            #____Combination 5____#
                            distance_cost[4] = distances[routet[v1-1]][routet[v3-1]]+\
                                               distances[routet[v2]][routet[v1]]+\
                                               distances[routet[v2-1]][routet[v3]]-\
                                              (distances[routet[v1-1]][routet[v1]]+\
                                               distances[routet[v2-1]][routet[v2]]+\
                                               distances[routet[v3-1]][routet[v3]])

                            #____Combination 5____#                            
                            emission_cost[4] =  emission_gain(distances[routet[v1-1]][routet[v3-1]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                                comb5long_emission(distances,demands,routet[v2:v3][::-1],(load_list[v2-1]-load_list[v1-1]),lf)+\
                                                emission_gain(distances[routet[v2]][routet[v1]],load_list[v1-1]+(load_list[v3-1]-load_list[v2-1]),lf)-\
                                                emission_gain(distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                                comb4long_emission(distances,demands,routet[v1:v2],lf, -(load_list[v3-1]-load_list[v2-1]))+\
                                                emission_gain(distances[routet[v2-1]][routet[v3]]-distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)
                            #print(original_emission_cost + emission_cost[4])
                            #print(vehicle_emissions(lf, [solution[trip][:v1] + solution[trip][v2:v3][::-1] + solution[trip][v1:v2] + solution[trip][v3:]], demands, distances))
                            
                            #____Combination 6____#
                            distance_cost[5] = distances[routet[v1-1]][routet[v2]]+\
                                               distances[routet[v3-1]][routet[v2-1]]+\
                                               distances[routet[v1]][routet[v3]]-\
                                              (distances[routet[v1-1]][routet[v1]]+\
                                               distances[routet[v2-1]][routet[v2]]+\
                                               distances[routet[v3-1]][routet[v3]])

                            emission_cost[5]  = emission_gain(distances[routet[v1-1]][routet[v2]]-distances[routet[v1-1]][routet[v1]],(load_list[v1-1]),lf)+\
                                                comb4long_emission(distances,demands,routet[v2:v3],lf, sum(demands[routet[v1:v2]]))+\
                                                emission_gain(distances[routet[v3-1]][routet[v2-1]],load_list[v1-1]+(load_list[v3-1]-load_list[v2-1]),lf)-\
                                                emission_gain(distances[routet[v2-1]][routet[v2]],load_list[v2-1],lf)+\
                                                comb6long_emission(distances,demands,routet[v1:v2][::-1],load_list[v3-1]-load_list[v2-1],lf)+\
                                                emission_gain(distances[routet[v1]][routet[v3]]-distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)
                            #print(original_emission_cost + emission_cost[5])
                            #print(vehicle_emissions(lf, [solution[trip][:v1] + solution[trip][v2:v3] + solution[trip][v1:v2][::-1] + solution[trip][v3:]], demands, distances))
                            
                            
                            #____Combination 7____#
                            distance_cost[6] = distances[routet[v1-1]][routet[v3-1]]+\
                                               distances[routet[v1]][routet[v3]]-\
                                              (distances[routet[v1-1]][routet[v1]]+\
                                               distances[routet[v3-1]][routet[v3]])
                            
                            emission_cost[6]  = emission_gain(distances[routet[v1-1]][routet[v3-1]]-distances[routet[v1-1]][routet[v1]],load_list[v1-1],lf)+\
                                                long_emission(distances,demands,routet[v1:v3][::-1],lf)+\
                                                emission_gain(distances[routet[v1]][routet[v3]]-distances[routet[v3-1]][routet[v3]],load_list[v3-1],lf)
                            #print(original_emission_cost + emission_cost[6])
                            #print(vehicle_emissions(lf, [solution[trip][:v1] + solution[trip][v2:v3][::-1] + solution[trip][v1:v2][::-1] + solution[trip][v3:]], demands, distances))
                            
                            for neighbor in range(7):
                                distance_cost[neighbor] = original_distance_cost + distance_cost[neighbor]
                                emission_cost[neighbor] = original_emission_cost + emission_cost[neighbor]
                                weighted_cost[neighbor] = w * 0.98 * distance_cost[neighbor] + (1-w) * 0.000097 * emission_cost[neighbor]
                                
                                td = total_dist + distance_cost[neighbor]
                                te = total_ems  + emission_cost[neighbor]

                                distance_list,emission_list = is_pareto(distance_list,emission_list,td,te)
                            
                            best_combination = min(range(0,7), key = lambda x: weighted_cost[x])
                            
                        
                                    
                            if weighted_cost[best_combination] < original_cost:
                                end_time = time.perf_counter()
                                runtime  = end_time - start_time
                                tripTime.append(runtime)
                                total_solution_distance = total_solution_distance - original_distance_cost + distance_cost[best_combination]
                                total_solution_emission = total_solution_emission - original_emission_cost + emission_cost[best_combination]
                                original_distance_cost = distance_cost[best_combination]
                                original_emission_cost = emission_cost[best_combination]
                                original_cost = weighted_cost[best_combination]
                                
                                if best_combination == 0:
                                    broutet = solution[trip][:v1] + solution[trip][v1:v2][::-1] + solution[trip][v2:]
                                
                                elif best_combination == 1:
                                    broutet = solution[trip][:v2] + solution[trip][v2:v3][::-1] + solution[trip][v3:]
                                    
                                elif best_combination == 2:
                                    broutet = solution[trip][:v1] + solution[trip][v1:v2][::-1] + solution[trip][v2:v3][::-1] +solution[trip][v3:]
                                    
                                elif best_combination == 3:
                                    broutet = solution[trip][:v1] + solution[trip][v2:v3] + solution[trip][v1:v2] + solution[trip][v3:]
                                    
                                elif best_combination == 4:
                                    broutet = solution[trip][:v1] + solution[trip][v2:v3][::-1] + solution[trip][v1:v2] + solution[trip][v3:]
                                
                                elif best_combination == 5:
                                    broutet = solution[trip][:v1] + solution[trip][v2:v3] + solution[trip][v1:v2][::-1] + solution[trip][v3:]
                                    
                                elif best_combination == 6:
                                    broutet = solution[trip][:v1] + solution[trip][v2:v3][::-1] + solution[trip][v1:v2][::-1] + solution[trip][v3:]
                            
                                reversedGain = long_emission(distances,demands,broutet[::-1],lf)
                                if reversedGain < 0:
                                    count.append(1)
                                else:
                                    count.append(0)
                                #print(solution[trip])
                                #print(solution[trip][v1] , solution[trip][v2] , solution[trip][v3])
                                solution[trip]= broutet
                                
                                weighted_improv_dist.append(total_solution_distance)
                                weighted_improv_ems.append(total_solution_emission)
                                weighted_improv_cost.append(w * 0.98 * total_solution_distance + (1-w) * 0.000097 * total_solution_emission)
                                emission_factor.append(total_solution_emission/(0.621371 * total_solution_distance))
                                #print(solution[trip])
                                #print(f'Combination {best_combination+1}')
                                
                                #print(original_distance_cost)
                                #print(total_distances([solution[trip]],distances))
                                #print(original_emission_cost)
                                #print(vehicle_emissions(lf, [solution[trip]], demands, distances))
                        
                                #print('-'*100)
                                improved = True
                                break
        endDistanceCost.append(total_solution_distance)
        endEmissionCost.append(total_solution_emission)
        improv_cost.append(list(zip(weighted_improv_dist,weighted_improv_ems)))
        iter_cost.append(weighted_improv_cost)
        timet.append(tripTime) 
        rev_count.append(count)
        ems_factor.append(emission_factor)
    return (zip(distance_list,emission_list), timet, zip(endDistanceCost,endEmissionCost), improv_cost, iter_cost, rev_count,ems_factor) 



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
end_solution = []
trendsolution = []
trendcost = []
reved_count = []
emsFactor_list = []

for file_part in instance_list:
    file_path        = fr"C:\Users\Muhammad Syarif\Vehicle Routing Problem\REVISED LOCAL SEARCH\Dataset\{file_part}.xlsx"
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
    revisedsolution, compTime, revEndSolution,solutiontrend, weightedcost,reverseCount, emsFactor = intra3opt(localsolution,weightage,lf,dist_matrix, demands,cap)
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


excel_filename = "THEFORMULATION - (Pareto) First Improvement 3-Opt.xlsx"
with pd.ExcelWriter(excel_filename) as writer:
    df_all_solutions.to_excel(writer, sheet_name='Reversed Pareto')
    df_computationTime.to_excel(writer, sheet_name='Computation Time')
    df_end_solution.to_excel(writer, sheet_name='End Solution for Every Weight')
    df_trendsolution.to_excel(writer, sheet_name='Improving Solution')
    df_trendcost.to_excel(writer, sheet_name='Weighted Cost')
    df_revedcount.to_excel(writer, sheet_name='Reverse Evaluation')
    df_emsFactor_list.to_excel(writer, sheet_name='Emission Factor')
print(f"DataFrame has been exported to {excel_filename}.")