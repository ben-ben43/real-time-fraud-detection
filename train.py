from model_pipeline import get_model
from data_handler import get_stream
from river import metrics

model = get_model()
data_stream = get_stream('creditcard.csv')

# 1. Initialize metrics with classes pre-defined
trackers = {
    'ROCAUC': metrics.ROCAUC(),
    'Accuracy': metrics.Accuracy(),
    # Adding classes=[0, 1] prevents the sorting error
    'ConfusionMatrix': metrics.ConfusionMatrix(classes=[0, 1]) 
}

print("Starting training... Processing the stream.")

for i, (x, y) in enumerate(data_stream):
    # 2. Skip the first few rows for printing
    # Metric calculations (like ROCAUC) need at least a few samples to work
    if i == 0:
        model.learn_one(x, y)
        continue

    # Predict
    y_pred = model.predict_one(x)      
    y_prob = model.predict_proba_one(x) 
    
    if y == 1:
        for _ in range(50):
            model.learn_one(x, y)
    else:
        model.learn_one(x, y)
    
    # Update trackers
    trackers['ROCAUC'].update(y, y_prob)
    trackers['Accuracy'].update(y, y_pred)
    trackers['ConfusionMatrix'].update(y, y_pred)
    
    # 3. Print progress every 2000 rows
    if i % 5000 == 0:
        print(f"\n--- Progress at {i} rows ---")
        print(f"ROCAUC: {trackers['ROCAUC'].get():.4f}")
        print(f"Accuracy: {trackers['Accuracy'].get():.2%}")
        # This will now print a nice 2x2 table
        print(f"Confusion Matrix:\n{trackers['ConfusionMatrix']}")
    
    # Increase this to 50,000 to actually see some fraud cases!
    if i >= 100000: 
        break

print("\nFinal Results:")
print(f"Total Transactions: {i}")
print(f"Final ROCAUC: {trackers['ROCAUC'].get():.4f}")