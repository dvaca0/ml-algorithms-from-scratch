"""Multiple linear regression via the normal equation, from scratch (NumPy only).

Subsumes simple linear regression (just pass a single-column X).
"""
import numpy as np


class LinearRegression:
    def fit(self, X, y):
        X = np.column_stack([np.ones(len(X)), X])  # intercept term
        y = np.asarray(y).reshape(-1, 1)
        XtX = X.T @ X
        Xty = X.T @ y
        try:
            self.coef_ = np.linalg.solve(XtX, Xty).flatten()
        except np.linalg.LinAlgError:
            self.coef_ = (np.linalg.pinv(XtX) @ Xty).flatten()
        return self

    def predict(self, X):
        X = np.column_stack([np.ones(len(X)), X])
        return X @ self.coef_

    def score(self, X, y):
        """R^2."""
        y = np.asarray(y).flatten()
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
