import shap
import matplotlib.pyplot as plt
def explain(model, X_test):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    plt.figure()

    shap.summary_plot(shap_values[:,:,1], X_test)