"""Repeat the held-out comparison without changing the published results."""
import json
from stable import dest, test

if __name__ == "__main__":
    gain = json.loads((dest / "stable.json").read_text())["k"]
    for label, model, k in [("baseline", 0, 0), ("PPO + steering", 4, gain), ("steering only", 0, gain)]:
        print(label)
        test(model, range(801, 817), k)
