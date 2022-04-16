import re
import pandas as pd
import matplotlib.pyplot as plt

finalRes = {"epoch": [], "loss": [], "accuracy": []}
with open('logs2.txt') as f:
    lines = f.readlines()
    for line in lines:
        if line.startswith("Model") or line.startswith("Train"):
            continue
        #         print(line)
        temp = re.findall(".(\d+.+\d+)] - loss: (\d+.\d+) - accuracy: (\d+.\d+).+", line)
        if int(temp[0][0].split(", ")[1])-2000 == 10000:
            continue
        finalRes["epoch"].append(float(temp[0][0].split(", ")[0] + "." + str(int(temp[0][0].split(", ")[1])-2000)))
        finalRes["loss"].append(float(temp[0][1]))
        finalRes["accuracy"].append(float(temp[0][2]))

df = pd.DataFrame().from_dict(finalRes)
df_viz = df.cumsum()
plt.figure()
df_viz.plot()
plt.show()
