# DDQN-vanilla-implementation
DDQN implementation open source with just pytorch (and tensorboard). Key details/troubleshotting in readme

# This implementation is a work in progress and has not been hyperparamater optimized. Use optuna as a suggestion.
Major fixes include: actually making it ddqn (not dqn). Basing training off of current state (extemely hard to find without help but occurs when you use the online for the next state after the current state leading to training on the wrong state).
Decreasing learning rate - more stable

Learning to lose was just a huge mess but it was strangely efficient in learning to lose hence the name