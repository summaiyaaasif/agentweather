"""Runs inside Hopsworks: reads the Feature Store and saves the features as a CSV file."""
import hopsworks

FEATURE_GROUP = "weather_features"

project = hopsworks.login()
fs = project.get_feature_store()
group = max(fs.get_feature_groups(name=FEATURE_GROUP), key=lambda g: g.version)
df = group.read()
print(f"Read {len(df)} rows from {FEATURE_GROUP} version {group.version}")
df.to_csv("features_export.csv", index=False)
project.get_dataset_api().upload("features_export.csv", "Resources", overwrite=True)
print("Export finished.")
