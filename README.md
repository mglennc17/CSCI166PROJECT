RUN INSTRUCTIONS (requires python)

py -m venv venv
.\venv\Scripts\activate.ps1
py -m pip install -r requirements.txt
py main.py

to change the current domain, simply modify the "GameID" variable on line 234 to the id corresponding to the desired domain. Number of training timesteps and the training policy can be modified on lines 249 and 250 respectively. The program records gameplay at 25% intervals during training and yields a loss chart and rewards chart after training is complete. The model used is stable baseline's DQN model with CnnPolicy by default.
