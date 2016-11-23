# [Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/pdf/1602.01783.pdf)
Brief overview: This paper trades experience replay from the original DQN paper for a multiprocess approach. Up to 16 threads and environments are run in parallel using a shared network. Another big introduction is the use of actor-critic methods which does away with e-Greedy exploration.

For a quick overview of hyperparameters look at muupan's [wiki page](https://github.com/muupan/async-rl/wiki)

## Implementation details
### Async Updates
Each learner is run in a thread with it's own environment. At a specified number of timesteps (5 is used in the paper) the thread runs a training step to update the network. In the paper, each thread saves a local copy of the master network and accumulates gradients. After 5 timesteps the accumulated gradients are sent to the master network using HogWild! style updates (it's just gradient updates with no locking). In this implementation, the inputs (based on a single threads play) are stored in a batch and processed all at once. By summing the loss over each example it is equivalent to accumulating gradients and removes the need to copy network parameters locally (to each thread). This also means that the gradients calculated are on the most up to date parameters (instead of lagging by however many steps pass until a new copy is performed). The difference between these approaches is unnoticeable because 5 steps is a very small amount of time but I would guess the original paper would have issues with large timesteps between updates.

### Network Structure and Initialization
The same network structure as outlined in the paper (which is also the original DQN structure, NOT the Nature article structure) is Conv2D 16 filters, 8x8 kernel, 4 stride -> Conv2d 32 filters, 4x4 kernel, 2 stride -> FullyConnected 256 units -> FullyConnected 3-18 units (depending on the number of actions for each game). All have ReLU nonlinearity except the final layer. The authors use the default Torch init ([Reference](https://github.com/muupan/async-rl/wiki)) while this implementation uses the default TFLearn init. 

### Environment
It's most likely the authors use the [Xitari environment](https://github.com/deepmind/xitari) (which is a fork of [ALE](https://github.com/mgbellemare/Arcade-Learning-Environment)). This implementation uses the current ALE found on github. The most notable difference is the number of possible actions for Pong (3 in Xitari 6 in ALE). The image processing is the same from the Nature article (resize to 84x84 with no cropping). But a lot of different ways of processing the image work.

## Algorithm Details
### A3C
From the paper it looks like they are minimizing the entropy of the Actor/Policy network, but that is not the case, entropy is maximized.