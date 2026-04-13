How to Run
Open two terminals (use the existing venv from majorProject):

Terminal 1 — Start the server + dashboard:


cd majorProject2/server
c:/Users/abhin/OneDrive/Desktop/Programming/SemesterProject/majorProject/major_project_env/Scripts/python.exe app.py
Then open http://127.0.0.1:5000 — the live dashboard loads.

Terminal 2 — Train (single client):


c:/Users/abhin/OneDrive/Desktop/Programming/SemesterProject/majorProject/major_project_env/Scripts/python.exe client/client.py data/client1.csv client_1
Or run 3 clients in parallel (the impressive demo):


c:/Users/abhin/OneDrive/Desktop/Programming/SemesterProject/majorProject/major_project_env/Scripts/python.exe client/orchestrator.py
# or for 3 rounds:
c:/Users/abhin/OneDrive/Desktop/Programming/SemesterProject/majorProject/major_project_env/Scripts/python.exe client/orchestrator.py --rounds 3
What you'll see on the dashboard
Panel	What it shows
Stats row	Active nodes, rounds, global accuracy, HDFS block count
Network Topology	SVG diagram — nodes glow orange while training, blue while sending, green when done. Animated particles fly to the server
Node Training Progress	Per-client progress bars with live status
HDFS Block Store	Every block ID, which DataNode holds it, how many rows
MapReduce Tracker	Map/Shuffle/Reduce phase bars animate as training progresses, job list
Accuracy Chart	Line chart of global accuracy improving over rounds
Round History	Table of every completed round
Event Log	Live timestamped system events
Project structure

majorProject2/
├── server/
│   ├── app.py                  ← Flask + SocketIO server
│   ├── aggregation.py          ← FedAvg algorithm
│   ├── hadoop_layer/
│   │   ├── hdfs_sim.py         ← HDFS (blocks, DataNodes)
│   │   ├── mapreduce_sim.py    ← MapReduce job tracker
│   │   └── yarn_sim.py         ← YARN resource manager
│   └── static/                 ← Dashboard (HTML + CSS + JS)
├── client/
│   ├── client.py               ← FL training client
│   └── orchestrator.py         ← Multi-client parallel launcher
└── data/                       ← client1.csv, client2.csv, client3.csv, heart.csv