import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
import os
from collections import deque
import random
import gymnasium as gym
from torch.utils import SummaryWriter
#double q impl
env = gym.make("CartPole-v1")#change
n_actions = env.action_space.n

MODEL=Path("models")
MODEL.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "" #change this
MODEL_PATH = MODEL / MODEL_NAME
device = "cuda" if torch.cuda.is_available() else "cpu"
FRAMES = 1
UPDATE_DELAY = 1000
SAMPLE = 32
COPY_DELAY = 100000
LEARNING_RATE = 0.001
DISCOUNT = 0.99
EPSILON = 1.0
EPSILON_DECAY = 0.99995
MIN_EPSILON = 0.1
MEMORY_SIZE = 50000
TIMESTEPS = 10000000


TRAIN=True #editable
LOSS_FN = nn.HuberLoss(delta=1.0, reduction='mean') # For DDQN, use mean squared error between predicted Q-values and target Q-values
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(4, 32)
        self.fc2 = nn.Linear(32, 128)
        self.fc3 = nn.Linear(128, 3) #final reward preditctions [0 up 1 down 2 nothing]
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        return x
class Buffer:
    def __init__(self, size):
        self.size = size
        self.buffer = deque(maxlen=size)
    def add(self, state, action, reward, next_state, done, time_in_run=None):
            self.buffer.append((state, action, reward, next_state, done, time_in_run))
    def sample(self, batch_size, bias=False, a=0.0, b = 0.01): # c affects bias
            if not bias:
                batch = random.sample(self.buffer, batch_size)
            else:
                # Extract time_in_run for each transition
                times = np.array([transition[5] for transition in self.buffer], dtype=np.float32)
                # Compute probabilities proportional to (time_in_run + c)
                probs = times * a
                probs += b
                probs /= probs.sum()
                indices = np.random.choice(len(self.buffer), size=batch_size, replace=False, p=probs)
                batch = [self.buffer[i] for i in indices]
                return batch
        


def save(filepath, online, target, BUFFER, EPSILON, time_step):
    state = {
        "online": online.state_dict(),
        "target": target.state_dict(),
        "buffer": BUFFER,
        "epsilon": EPSILON,
        "time_step": time_step
    }
    torch.save(state, filepath)
    print(f"Model saved to {filepath} at time_step {time_step}")

def load(filepath, online, target):
    if not os.path.exists(filepath):
        print(f"File {filepath} does not exist.")
        return deque(), 1.0, 0
    state = torch.load(filepath, map_location=torch.device(device))
    online.load_state_dict(state["online"])
    target.load_state_dict(state["target"])
    buffer = state["buffer"]
    epsilon = state["epsilon"]
    time_step = state["time_step"]
    print(f"Resumed from time_step {time_step}")
    return (buffer, epsilon, time_step)
def check_episode_end(stuff):
    #figure it out
    #glhf
    pass




##datahandling — Good luck!




def accuracy(y_true, y_pred):
    correct = (y_true == y_pred).sum().item()
    acc = correct / len(y_true)*100
    return acc
cnt=0
target = Network()
online = Network()
target.to(device)
online.to(device)
BUFFER = Buffer(size=MEMORY_SIZE)
target.eval()
online.train()
optimizer = torch.optim.RMSprop(online.parameters(), lr=0.001, alpha=0.99, eps=1e-8)  #editable
BUFFER, EPSILON, cnt=load(MODEL_PATH, online, target)
def select_action(state, epsilon, online_net, n_actions):
    if np.random.rand() < epsilon:
        # Explore: random action
        return np.random.randint(n_actions)
    else:
        # Exploit: best action from online network
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            q_values = online_net(state_tensor)
        return torch.argmax(q_values, dim=1).item()
print(f"Training on {device}. Press ctrl+c to stop training.")
try:
    while cnt<TIMESTEPS:
        action = select_action(obs, EPSILON, online, n_actions)
        r_pred = online(obs)[action] #get reward prediction
        r_imed = env.get_reward()
        env.take_action() #fix it
        BUFFER.add(obs, action, r_imed, env.get_state(), env.is_done(), env.time_in_run) #add to buffer
        #reward should be r_imed + max(target(next_state))*discount
        r_after = torch.argmax(target(next_state)) #figure out next_state
        loss = LOSS_FN(r_pred, r_imed + r_after * DISCOUNT)
        EPSILON=max(MIN_EPSILON, EPSILON * EPSILON_DECAY)
        cnt +=1
        if cnt % UPDATE_DELAY == 0:
             optimizer.zero_grad()
             loss.backward()
             optimizer.step()
        if cnt % COPY_DELAY == 0:
            target.load_state_dict(online.state_dict())
            target.eval()


except KeyboardInterrupt:
    print("Training interrupted. Saving model...")
    save(online, MODEL_PATH, online, target, BUFFER, EPSILON, cnt)

