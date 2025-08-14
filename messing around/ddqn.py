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
from torch.utils.tensorboard import SummaryWriter
import torch.serialization
#this temp can be used for practically everything
#double q impl
env = gym.make("CartPole-v1")
n_actions = env.action_space.n
obs, info = env.reset()
obs=torch.tensor(obs, dtype=torch.float32)
writer = SummaryWriter("runs/cartpole_ddqn")

MODEL=Path("models")
MODEL.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "CartPole-DDQN" #change this
MODEL_PATH = MODEL / MODEL_NAME
device = "cuda" if torch.cuda.is_available() else "cpu"
FRAMES = 1
UPDATE_DELAY = 1000
SAMPLE = 64
COPY_DELAY = 20000
LEARNING_RATE = 1e-5
DISCOUNT = 0.99
EPSILON = 1
EPSILON_DECAY = 0.99998
MIN_EPSILON = 0.001
MEMORY_SIZE = 50000
TIMESTEPS = 10000000
LAYER_SIZES=[16,16]
features = 4
classes = 2


TRAIN=True #editable
LOSS_FN = nn.HuberLoss(delta=1.0, reduction='mean') # For DDQN, use mean squared error between predicted Q-values and target Q-values
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(features, LAYER_SIZES[0])
        self.fc2 = nn.Linear(LAYER_SIZES[0], LAYER_SIZES[1])
        # Q-values should be unbounded; do NOT apply activation on the last layer
        self.fc3 = nn.Linear(LAYER_SIZES[1], classes)
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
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
                times = np.array([transition[5] if transition[5] is not None else 0.0 for transition in self.buffer], dtype=np.float32)
                # Compute probabilities proportional to (time_in_run * a + b)
                probs = times * a + b
                # Avoid division by zero
                total = probs.sum()
                if total <= 0:
                    probs = np.ones_like(probs) / len(probs)
                else:
                    probs = probs / total
                indices = np.random.choice(len(self.buffer), size=batch_size, replace=False, p=probs)
                batch = [self.buffer[i] for i in indices]
            return batch
        

BUFFER = Buffer(size=MEMORY_SIZE)
def save(filepath, online, target, BUFFER, EPSILON, time_step, reward_history, loss_history):
    state = {
        "online": online.state_dict(),
        "target": target.state_dict(),
        "buffer": BUFFER,
        "epsilon": EPSILON,
        "time_step": time_step,
        "rewards": reward_history,
        "loss-history": loss_history
    }
    torch.save(state, filepath)
    print(f"Model saved to {filepath} at time_step {time_step}")

def load(filepath, online, target):
    if not os.path.exists(filepath):
        print(f"File {filepath} does not exist.")
        return Buffer(MEMORY_SIZE), 1.0, 0, [], []
    
    torch.serialization.add_safe_globals([Buffer])
    state = torch.load(filepath, map_location=torch.device(device), weights_only=False)
    online.load_state_dict(state["online"])
    target.load_state_dict(state["target"])
    buffer = state["buffer"]
    epsilon = state["epsilon"]
    time_step = state["time_step"]
    reward_history = state["rewards"]
    loss_history = state["loss-history"]
    print(f"Resumed from time_step {time_step}")
    return (buffer, epsilon, time_step, reward_history, loss_history)

def select_action(state, epsilon, online):
    if np.random.rand() < epsilon:
        # Explore: random action
        return env.action_space.sample()
    else:
        # Exploit: best action from online network
        if isinstance(state, torch.Tensor):
            state_tensor = state.to(device).unsqueeze(0)
        else:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            q_values = online(state_tensor)
        return torch.argmax(q_values, dim=1).item()



##datahandling — Good luck!


cnt=0
target = Network()
online = Network()
target.to(device)
online.to(device)
BUFFER = Buffer(size=MEMORY_SIZE)
target.eval()
online.train()
optimizer = torch.optim.RMSprop(online.parameters(), lr=LEARNING_RATE)  #editable
BUFFER, EPSILON, cnt, reward_history, loss_history=load(MODEL_PATH, online, target)

print(f"Training on {device}. Press ctrl+c to stop training.")
try:
    obs, info = env.reset()
    total_reward = 0
    while cnt<TIMESTEPS:
        # Work with numpy for storage in replay memory
        obs_np = obs.cpu().numpy() if isinstance(obs, torch.Tensor) else np.asarray(obs, dtype=np.float32)

        action = select_action(obs_np, EPSILON, online)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Store transition
        BUFFER.add(obs_np, action, reward, next_obs, done, total_reward)

        # Train once we have enough samples
        if len(BUFFER.buffer) >= SAMPLE*20:
            batch = BUFFER.sample(SAMPLE)
            states, actions, rewards, next_states, dones, _ = zip(*batch)

            states = torch.tensor(np.array(states), dtype=torch.float32, device=device)
            actions_t = torch.tensor(actions, dtype=torch.long, device=device)
            rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=device)
            dones_t = torch.tensor(dones, dtype=torch.float32, device=device)
            with torch.no_grad():
    # Use the online network to choose the best action for next_states
                # Use the target network to evaluate the Q-value of the selected actions
                next_actions = online(next_states).argmax(dim=1, keepdim=True)
    # Target network evaluates those actions
                next_q = target(next_states).gather(1, next_actions).squeeze(1)
            # Current Q values
            q_values = torch.gather(online(states), 1, actions_t.unsqueeze(1)).squeeze(1)
            # DDQN targets
            
            targets = rewards_t + (1 - dones_t) * DISCOUNT * next_q
            loss = LOSS_FN(q_values, targets)
            loss_history.append(float(loss.detach().cpu()))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), 20)
            optimizer.step()

        EPSILON=max(MIN_EPSILON, EPSILON * EPSILON_DECAY)
        total_reward += reward
        obs = next_obs
        if(truncated or terminated):
            obs, info = env.reset()
            writer.add_scalar("Reward/Episode", total_reward, cnt)
            reward_history.append(total_reward)
            total_reward=0
        cnt +=1
        if cnt % UPDATE_DELAY == 0:
             local_r = reward_history[-100:]
             if len(local_r) > 0:
                 writer.add_scalar("Reward/MovingAverage", float(np.mean(local_r)), cnt)
                 writer.add_scalar("loss/time", float(np.mean(loss_history[-100:])), cnt)
                 print(f"Step {cnt}, Epsilon: {EPSILON:.4f}, Mean Reward: {float(np.mean(local_r)):.2f}, Loss: {float(np.mean(loss_history[-100:])):.4f}")
        if cnt % COPY_DELAY == 0:
            target.load_state_dict(online.state_dict())
            target.eval()
            save(MODEL_PATH, online, target, BUFFER, EPSILON, cnt, reward_history, loss_history)


except KeyboardInterrupt:
    print("Training interrupted. Saving model...")
    save(MODEL_PATH, online, target, BUFFER, EPSILON, cnt, reward_history, loss_history)

writer.close()