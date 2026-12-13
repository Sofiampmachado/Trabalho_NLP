from sklearn.metrics import classification_report, confusion_matrix

def report(y_true, y_pred, name):
    print(f"\n=== {name} ===")
    print(classification_report(y_true, y_pred, digits=3,
                                target_names=["no-hate", "hate"]))
    print(confusion_matrix(y_true, y_pred))