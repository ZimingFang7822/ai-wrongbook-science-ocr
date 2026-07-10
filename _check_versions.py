import subprocess
result = subprocess.run(
    ["pip", "list"],
    capture_output=True, text=True,
)
for line in result.stdout.splitlines():
    if any(k in line.lower() for k in ["paddle", "torch", "ultralytics", "paddlex"]):
        print(line)
