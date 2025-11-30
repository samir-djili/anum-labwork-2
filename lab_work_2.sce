// =============================================================================
// Numerical Analysis - Lab Work 2
// Iterative Methods: Jacobi, Gauss-Seidel, SOR, and Optimal Gradient Descent
// =============================================================================

// =============================================================================
// Function Implementations
// =============================================================================

// Jacobi Method
function [X, iterations, operations] = Jacobi(A, b, epsilon)
    n = size(A, 1);
    X = zeros(n, 1);  // Initial guess
    X_new = zeros(n, 1);
    iterations = 0;
    operations = 0;
    max_iter = 10000;
    
    while iterations < max_iter
        for i = 1:n
            sum_val = 0;
            for j = 1:n
                if j ~= i then
                    sum_val = sum_val + A(i,j) * X(j);
                    operations = operations + 2; // multiplication + addition
                end
            end
            X_new(i) = (b(i) - sum_val) / A(i,i);
            operations = operations + 2; // subtraction + division
        end
        
        // Check convergence
        residual = norm(A * X_new - b);
        operations = operations + n^2 + n; // matrix-vector multiplication + norm
        
        if residual < epsilon then
            X = X_new;
            break;
        end
        
        X = X_new;
        iterations = iterations + 1;
    end
endfunction

// Gauss-Seidel Method
function [X, iterations, operations] = GaussSeidel(A, b, epsilon)
    n = size(A, 1);
    X = zeros(n, 1);  // Initial guess
    iterations = 0;
    operations = 0;
    max_iter = 10000;
    
    while iterations < max_iter
        X_old = X;
        for i = 1:n
            sum_val1 = 0;
            sum_val2 = 0;
            
            // Lower triangular part (already updated)
            for j = 1:i-1
                sum_val1 = sum_val1 + A(i,j) * X(j);
                operations = operations + 2; // multiplication + addition
            end
            
            // Upper triangular part (not yet updated)
            for j = i+1:n
                sum_val2 = sum_val2 + A(i,j) * X_old(j);
                operations = operations + 2; // multiplication + addition
            end
            
            X(i) = (b(i) - sum_val1 - sum_val2) / A(i,i);
            operations = operations + 3; // two subtractions + division
        end
        
        // Check convergence
        residual = norm(A * X - b);
        operations = operations + n^2 + n; // matrix-vector multiplication + norm
        
        if residual < epsilon then
            break;
        end
        
        iterations = iterations + 1;
    end
endfunction

// Optimal Gradient Descent Method
function [X, iterations, operations] = OGD(A, b, epsilon)
    n = size(A, 1);
    X = zeros(n, 1);  // Initial guess
    r = b - A * X;    // Initial residual
    iterations = 0;
    operations = n^2 + n; // Initial residual calculation
    
    max_iter = 10000;
    
    while iterations < max_iter
        // Compute optimal step size
        Ar = A * r;
        numerator = r' * r;
        denominator = r' * Ar;
        alpha = numerator / denominator;
        
        operations = operations + n^2 + 4*n + 2; // matrix-vector + dot products + division
        
        // Update solution
        X = X + alpha * r;
        operations = operations + 2*n; // vector addition + scalar multiplication
        
        // Update residual
        r = b - A * X;
        operations = operations + n^2 + n; // matrix-vector + vector subtraction
        
        // Check convergence
        if norm(r) < epsilon then
            break;
        end
        
        iterations = iterations + 1;
    end
endfunction

// Successive Over-Relaxation (SOR) Method
function [X, iterations, operations] = SOR(A, b, epsilon, omega)
    n = size(A, 1);
    X = zeros(n, 1);  // Initial guess
    iterations = 0;
    operations = 0;
    max_iter = 10000;
    
    while iterations < max_iter
        X_old = X;
        for i = 1:n
            sum_val1 = 0;
            sum_val2 = 0;
            
            // Lower triangular part (already updated)
            for j = 1:i-1
                sum_val1 = sum_val1 + A(i,j) * X(j);
                operations = operations + 2; // multiplication + addition
            end
            
            // Upper triangular part (not yet updated)
            for j = i+1:n
                sum_val2 = sum_val2 + A(i,j) * X_old(j);
                operations = operations + 2; // multiplication + addition
            end
            
            // SOR update
            X(i) = (1 - omega) * X_old(i) + (omega / A(i,i)) * (b(i) - sum_val1 - sum_val2);
            operations = operations + 7; // multiple operations
        end
        
        // Check convergence
        residual = norm(A * X - b);
        operations = operations + n^2 + n; // matrix-vector multiplication + norm
        
        if residual < epsilon then
            break;
        end
        
        iterations = iterations + 1;
    end
endfunction

// =============================================================================
// Test Matrix Generators
// =============================================================================

// Generate strictly diagonally dominant matrix
function A = generate_diagonally_dominant(n)
    A = rand(n, n) * 2 - 1;  // Random matrix between -1 and 1
    for i = 1:n
        row_sum = sum(abs(A(i,:))) - abs(A(i,i));
        A(i,i) = row_sum + 1 + rand();  // Ensure diagonal dominance
    end
endfunction

// Generate tridiagonal matrix
function A = generate_tridiagonal(n)
    A = zeros(n, n);
    for i = 1:n
        if i > 1 then
            A(i,i-1) = rand();
        end
        A(i,i) = 2 + rand();  // Strong diagonal
        if i < n then
            A(i,i+1) = rand();
        end
    end
endfunction

// Generate well-conditioned positive definite matrix
function A = generate_well_conditioned(n)
    A = rand(n, n);
    A = A * A';  // Make symmetric
    A = A + n * eye(n, n);  // Make diagonally dominant and positive definite
endfunction

// Generate Hilbert matrix (ill-conditioned)
function A = generate_hilbert(n)
    A = zeros(n, n);
    for i = 1:n
        for j = 1:n
            A(i,j) = 1 / (i + j - 1);
        end
    end
endfunction

// Generate nearly singular positive definite matrix
function A = generate_nearly_singular(n)
    A = rand(n, n);
    A = A * A';  // Make symmetric positive definite
    [U,S,V] = svd(A);
    S(n,n) = 1e-10;  // Make one eigenvalue very small
    A = U * S * V';
endfunction

// =============================================================================
// Test Functions
// =============================================================================

// First Test Set: Jacobi vs Gauss-Seidel
function test_set_1()
    epsilon = 1e-4;
    n = 50;
    
    printf("\n=== FIRST TEST SET: Jacobi vs Gauss-Seidel ===\n");
    printf("Matrix size: %d, Tolerance: %g\n\n", n, epsilon);
    
    // Test 1: Strictly Diagonally Dominant Matrix
    printf("1. Strictly Diagonally Dominant Matrix:\n");
    A = generate_diagonally_dominant(n);
    b = rand(n, 1);
    
    [X_j, iter_j, ops_j] = Jacobi(A, b, epsilon);
    [X_gs, iter_gs, ops_gs] = GaussSeidel(A, b, epsilon);
    
    printf("   Jacobi:      %d iterations, %d operations\n", iter_j, ops_j);
    printf("   Gauss-Seidel: %d iterations, %d operations\n", iter_gs, ops_gs);
    printf("   Ratio (J/GS): %.2f (iterations), %.2f (operations)\n\n", ...
           iter_j/iter_gs, ops_j/ops_gs);
    
    // Test 2: Tridiagonal Matrix
    printf("2. Tridiagonal Matrix:\n");
    A = generate_tridiagonal(n);
    b = rand(n, 1);
    
    [X_j, iter_j, ops_j] = Jacobi(A, b, epsilon);
    [X_gs, iter_gs, ops_gs] = GaussSeidel(A, b, epsilon);
    
    printf("   Jacobi:      %d iterations, %d operations\n", iter_j, ops_j);
    printf("   Gauss-Seidel: %d iterations, %d operations\n", iter_gs, ops_gs);
    printf("   Ratio (J/GS): %.2f (iterations), %.2f (operations)\n\n", ...
           iter_j/iter_gs, ops_j/ops_gs);
endfunction

// Second Test Set: All three methods
function test_set_2()
    epsilon = 1e-4;
    n = 30;  // Smaller size for ill-conditioned matrices
    
    printf("\n=== SECOND TEST SET: All Three Methods ===\n");
    printf("Matrix size: %d, Tolerance: %g\n\n", n, epsilon);
    
    // Test 1: Well-conditioned Positive Definite Matrix
    printf("1. Well-conditioned Positive Definite Matrix:\n");
    A = generate_well_conditioned(n);
    b = rand(n, 1);
    
    [X_j, iter_j, ops_j] = Jacobi(A, b, epsilon);
    [X_gs, iter_gs, ops_gs] = GaussSeidel(A, b, epsilon);
    [X_ogd, iter_ogd, ops_ogd] = OGD(A, b, epsilon);
    
    printf("   Jacobi:      %d iterations, %d operations\n", iter_j, ops_j);
    printf("   Gauss-Seidel: %d iterations, %d operations\n", iter_gs, ops_gs);
    printf("   OGD:         %d iterations, %d operations\n\n", iter_ogd, ops_ogd);
    
    // Test 2: Hilbert Matrix (Ill-conditioned)
    printf("2. Hilbert Matrix (Ill-conditioned):\n");
    A = generate_hilbert(n);
    b = rand(n, 1);
    
    [X_j, iter_j, ops_j] = Jacobi(A, b, epsilon);
    [X_gs, iter_gs, ops_gs] = GaussSeidel(A, b, epsilon);
    [X_ogd, iter_ogd, ops_ogd] = OGD(A, b, epsilon);
    
    printf("   Jacobi:      %d iterations, %d operations\n", iter_j, ops_j);
    printf("   Gauss-Seidel: %d iterations, %d operations\n", iter_gs, ops_gs);
    printf("   OGD:         %d iterations, %d operations\n\n", iter_ogd, ops_ogd);
    
    // Test 3: Nearly Singular Matrix
    printf("3. Nearly Singular Positive Definite Matrix:\n");
    A = generate_nearly_singular(n);
    b = rand(n, 1);
    
    [X_j, iter_j, ops_j] = Jacobi(A, b, epsilon);
    [X_gs, iter_gs, ops_gs] = GaussSeidel(A, b, epsilon);
    [X_ogd, iter_ogd, ops_ogd] = OGD(A, b, epsilon);
    
    printf("   Jacobi:      %d iterations, %d operations\n", iter_j, ops_j);
    printf("   Gauss-Seidel: %d iterations, %d operations\n", iter_gs, ops_gs);
    printf("   OGD:         %d iterations, %d operations\n\n", iter_ogd, ops_ogd);
endfunction

// Additional SOR test
function test_sor()
    epsilon = 1e-4;
    n = 50;
    
    printf("\n=== SOR METHOD TEST ===\n");
    printf("Matrix size: %d, Tolerance: %g\n\n", n, epsilon);
    
    A = generate_tridiagonal(n);
    b = rand(n, 1);
    
    omega_values = [0.5, 1.0, 1.5];
    
    for i = 1:length(omega_values)
        omega = omega_values(i);
        [X_sor, iter_sor, ops_sor] = SOR(A, b, epsilon, omega);
        printf("SOR (omega=%.1f): %d iterations, %d operations\n", ...
               omega, iter_sor, ops_sor);
    end
endfunction

// =============================================================================
// Main Execution
// =============================================================================

// Run all tests
printf("Numerical Analysis - Lab Work 2\n");
printf("Iterative Methods Comparison\n");
printf("=============================\n\n");

test_set_1();
test_set_2();
test_sor();

printf("\nAll tests completed!\n");