import pandas as pd
df = pd.DataFrame([{"a": 1, "b": 2}])  # hoặc đọc file, hoặc tạo DataFrame mẫu
df.to_csv("logs/vi_pham.csv", index=False)