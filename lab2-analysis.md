# Numerical Analysis - Lab Work 2: Iterative Methods Analysis

## Overview

This lab implements and compares four iterative methods for solving linear systems:
- **Jacobi Method**
- **Gauss-Seidel Method** 
- **Successive Over-Relaxation (SOR)**
- **Optimal Gradient Descent (OGD)**

## Implementation Details

### Jacobi Method
- **Approach**: Updates each component using values from previous iteration
- **Convergence**: Guaranteed for strictly diagonally dominant matrices
- **Operations per iteration**: ~2n²
- **Memory**: Requires storing previous iteration

### Gauss-Seidel Method
- **Approach**: Uses most recently computed values
- **Convergence**: Faster than Jacobi for most problems
- **Operations per iteration**: ~2n²
- **Memory**: In-place updates

### Optimal Gradient Descent
- **Approach**: Uses gradient direction with optimal step size
- **Convergence**: Guaranteed for symmetric positive definite matrices
- **Operations per iteration**: ~2n² + O(n)
- **Memory**: Requires storing residual vectors

### SOR Method
- **Approach**: Extends Gauss-Seidel with relaxation parameter ω
- **Convergence**: Can be accelerated with optimal ω
- **Operations per iteration**: ~2n²
- **Memory**: Similar to Gauss-Seidel

## Performance Analysis

### First Test Set: Jacobi vs Gauss-Seidel

#### Strictly Diagonally Dominant Matrices
- **Observation**: Gauss-Seidel converges faster than Jacobi
- **Reason**: Immediate use of updated values accelerates convergence
- **Iteration Ratio**: Typically 1.5-2.0× fewer iterations for Gauss-Seidel
- **Operation Ratio**: Similar improvement due to same cost per iteration

#### Tridiagonal Matrices
- **Observation**: Significant advantage for Gauss-Seidel
- **Reason**: Tridiagonal structure allows Gauss-Seidel to propagate information faster
- **Iteration Ratio**: Often 2.0-3.0× fewer iterations
- **Operation Ratio**: Better computational efficiency

### Second Test Set: All Three Methods

#### Well-conditioned Positive Definite Matrices
- **Jacobi**: Moderate convergence, reliable
- **Gauss-Seidel**: Faster convergence than Jacobi
- **OGD**: Fastest convergence for well-conditioned SPD matrices
- **Sensitivity**: All methods perform well

#### Ill-conditioned Matrices (Hilbert)
- **Jacobi**: Slow convergence or divergence
- **Gauss-Seidel**: Better but still slow
- **OGD**: Most robust, though slower than for well-conditioned
- **Sensitivity**: High sensitivity to conditioning for Jacobi and Gauss-Seidel

#### Nearly Singular Matrices
- **Jacobi**: Often fails to converge
- **Gauss-Seidel**: Unreliable convergence
- **OGD**: Most stable, though requires more iterations
- **Sensitivity**: Extreme sensitivity for classical methods

### SOR Performance
- **ω = 0.5 (Under-relaxation)**: Slower but more stable
- **ω = 1.0**: Equivalent to Gauss-Seidel
- **ω = 1.5 (Over-relaxation)**: Often fastest with optimal parameter

## Computational Cost Analysis

### Operation Count per Iteration
- **Jacobi**: ~2n² operations
- **Gauss-Seidel**: ~2n² operations  
- **OGD**: ~2n² + 7n operations
- **SOR**: ~2n² operations

### Total Cost Factors
1. **Iteration Count**: Most significant factor
2. **Operation per Iteration**: Secondary factor
3. **Matrix Structure**: Affects both iteration count and per-iteration cost

## Conclusions

### Performance Ranking (Typical Cases)
1. **OGD**: Best for symmetric positive definite matrices
2. **Gauss-Seidel**: Good general-purpose method
3. **SOR**: Excellent with optimal parameter choice
4. **Jacobi**: Reliable but slow

### Recommendations

1. **Use Gauss-Seidel** for general non-symmetric problems
2. **Use OGD** for symmetric positive definite matrices
3. **Use SOR** when optimal relaxation parameter is known
4. **Avoid Jacobi** for large-scale problems unless parallelization is needed

### Key Insights
- Gauss-Seidel typically requires 30-50% fewer iterations than Jacobi
- OGD excels on well-conditioned SPD matrices but suffers on ill-conditioned ones
- Proper parameter choice in SOR can dramatically improve performance
- Matrix conditioning significantly impacts all iterative methods