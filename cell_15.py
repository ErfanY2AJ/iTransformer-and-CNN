# Prediction function
def predict(model, test_loader):
    model.eval()
    predictions = []
    actuals = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            predictions.extend(outputs.numpy())  # Store predictions
            actuals.extend(targets.numpy())  # Store actual values
    return np.array(predictions), np.array(actuals)

# Generate predictions and actuals
predictions, actuals = predict(model, test_loader)

# Plot predictions and actuals
plt.figure(figsize=(10, 5))
plt.plot(predictions, label='Predicted', color='blue', linestyle='--')
plt.plot(actuals, label='Actual', color='red', alpha=0.7)
plt.title('Predictions vs. Actual Values')
plt.xlabel('Time Steps')
plt.ylabel('Normalized Value')
plt.legend()
plt.show()
