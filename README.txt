Local search-based improvement heuristics are algorithms used in improving the initial solution (route) (generated randomly or using constructive heuristics). They used perturbation schemes known as the local search operators. 

For example, (1,0)-relocate (relocate one customer position into another)
Initial solution   : [A -> B -> C -> D -> E]
After perturbation : [A -> C -> D -> E -> B] (relocation of B)

Note that there are multiple relocation permutations in (1,0)-relocate. If the perturbed solution is improving, accept it; otherwise, check other permutations. Repeat until noimprovement can be made. 

Keywords:
First improvement (Simple hill climbing algorithm) - accept the first improving solution that they found
Best improvement (Steepest descent hill climbing algorithm) - check all possible permutations (with respect to the operator) and select the best solution
BRUTEFORCE - generate the permutation and then calculate its cost (time consuming especially for best improvement) 
THEFORMULATION - the exact cost of the solution is estimated using the change in cost formulation (derived) that eliminates the need to generate the solution first and then calculate its cost. (faster than brute force)
