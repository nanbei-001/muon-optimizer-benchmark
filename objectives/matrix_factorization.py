def matrix_factorization(target):
    def evaluate(left, right):
        residual = left @ right.T - target
        return 0.5 * residual.square().sum(), (residual @ right, residual.T @ left), residual.norm()
    return evaluate
