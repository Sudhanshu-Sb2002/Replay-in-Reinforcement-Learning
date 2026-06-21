import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
import seaborn as sns
sns.set()

def plot_reward_rates(reward_rates_dict: dict,costs,*, max_perf_thresh=0.95) -> matplotlib.axes.Axes:
    """
    Plots the average reward rate over the course of all episodes
    reward_rates: dict of (list of (list of rewards over episodes) over runs) over agents
    costs: dict of (list of (list of costs over episodes) over runs) over agents
    each element of costs is 3 numbers: physical steps, mental value iterations, replay steps.
    TODO: in each run, identify the iteration by which 95% of maximum performance is achieved. Then get the costs at that iteration and average across runs, then comprare across models
    """
    data = pd.DataFrame()
    for key, value in reward_rates_dict.items():
        if not value:
            continue
        reward_rates = np.array(value)
        df = pd.DataFrame(np.transpose(reward_rates))
        df['episode'] = range(reward_rates.shape[1])
        df = df.melt(id_vars='episode')
        df['agent'] = [key] * len(df)
        data = pd.concat([data, df])
    data = data.rename(columns={'value': 'reward rate'})
    ax= sns.lineplot(data=data, x='episode', y='reward rate', hue='agent')
    ax.axhline(y=10 / 14, linewidth=2, color='0.3', ls='--')
    ax.axhline(y=10 / 16, linewidth=2, color='0.3', ls='--')
    plt.show()

    # find the cost to reach
    Costs_Names=['N.Physical steps','N.Value Iterations','N.Replay Steps']
    n_models=len(reward_rates_dict.keys())
    n_runs=len(reward_rates_dict[list(reward_rates_dict.keys())[0]])
    costs_across_models=np.ones((n_models, n_runs,len(Costs_Names))) # initialize to ones because log scale
    for index,key in enumerate(costs.keys()):
        rewards_=np.array(reward_rates_dict[key])
        n_runs,n_episodes=rewards_.shape
        for i in range(n_runs):
            max_reward=np.max(rewards_[i,:])
            success_episode=np.where(rewards_[i,:]>=max_perf_thresh*max_reward)[0][0]
            costs_across_models[index,i,:]=np.array(costs[key][i][success_episode])

    # print the mean values (formatted) :<15 chars
    print('Mean costs across models:')
    print(f'{"Model":<25} {"Physical":<15} {"Value Iter":<15} {"Replays":<15}')
    for i in range(n_models):
        print(f'{list(reward_rates_dict.keys())[i]:<25} {np.mean(costs_across_models[i,:,0]):<15.0f} {np.mean(costs_across_models[i,:,1]):<15.0f} {np.mean(costs_across_models[i,:,2]):<15.0f}')


    # plot mean and std of costs across models
    fig,axs=plt.subplots(len(Costs_Names),1,figsize=(8,10))
    for i in range(len(Costs_Names)):
        axs[i].set_title(Costs_Names[i])
        axs[i].set_ylabel(Costs_Names[i])
        means_=np.mean(costs_across_models[:,:,i],axis=1)
        std_=np.std(costs_across_models[:,:,i],axis=1)
        sem_=std_/np.sqrt(n_runs)
        axs[i].errorbar(range(n_models),means_,sem_,marker='o')
        axs[i].set_xticks(range(n_models))
        axs[i].set_xticklabels(list(reward_rates_dict.keys()),rotation=20)
        axs[i].set_yscale('log')
    fig.tight_layout()
    plt.show()


class MattarDawMazePlot():
    """
    An object that can plot the agent's position, the Q-values and the replay in the maze
    """

    def __init__(self, current_state: int, Q_values: list):
        """
        We initialize the three plots using data from the agent
        """
        self._maze = np.array([[0, 1, 2, 3, 4, 5, 6, np.nan, 7],
                               [8, 9, np.nan, 10, 11, 12, 13, np.nan, 14],
                               [15, 16, np.nan, 17, 18, 19, 20, np.nan, 21],
                               [22, 23, np.nan, 24, 25, 26, 27, 28, 29],
                               [30, 31, 32, 33, 34, np.nan, 35, 36, 37],
                               [38, 39, 40, 41, 42, 43, 44, 45, 46]])

        self._agent_position = np.copy(self._maze)
        self._agent_position[self._maze >= 0] = 0
        self._agent_position[self._maze == current_state] = 1

        self._replay = np.copy(self._maze)
        self._replay[self._maze >= 0] = 0

        self._Q_max = np.copy(self._maze)
        for idx_x in range(self._Q_max.shape[0]):
            for idx_y in range(self._Q_max.shape[1]):
                if self._maze[idx_x, idx_y] >= 0:
                    self._Q_max[idx_x, idx_y] = Q_values[int(self._maze[idx_x, idx_y])]

        # Preparing the plots
        plt.ion()
        self._fig, self._ax = plt.subplots(nrows=1, ncols=3, figsize=(15, 4))
        self._ax[0].set_title("Map")
        self._ax[1].set_title("Updating")
        self._ax[2].set_title("Q-values")
        self._axim = np.array([self._ax[0].imshow(self._agent_position),
                               self._ax[1].imshow(self._replay),
                               self._ax[2].imshow(self._Q_max, vmin=0, vmax=10)])
        self._ax[0].autoscale()
        self._ax[1].autoscale()

        self._txt = np.empty((*self._maze.shape, ), dtype=matplotlib.text.Text)
        for idx_x in range(self._txt.shape[0]):
            for idx_y in range(self._txt.shape[1]):
                self._txt[idx_x, idx_y] = self._ax[2].text(idx_y, idx_x, f"{self._Q_max[idx_x, idx_y]: .2f}",
                                                      ha="center", va="center", color="w")
        plt.show()


    def update_agent_pos(self, state: int):
        """
        Updates the agent's position on the agent position plot
        """
        self._agent_position[self._agent_position > 0] = 0
        self._agent_position[self._maze == state] = 1
        self._axim[0].set_data(self._agent_position)
        self._fig.canvas.flush_events()
        plt.show()

    def update_Q_values(self, state: int, Q_max: float):
        """
        Updates the Q-value corresponding to a given state. If "clear" we erase the plot with the updates
        """
        # Updating the Replay
        max_val = np.nanmax(self._replay)
        self._replay[self._maze == state] = max_val + 1
        self._axim[1].set_data(self._replay)
        self._axim[1].autoscale()

        # Updating the Q-values
        self._Q_max[self._maze == state] = Q_max
        self._axim[2].set_data(self._Q_max)

        # Updating teh text
        [idx_x], [idx_y] = np.where(self._maze == state)
        self._txt[idx_x, idx_y].set_text(f"{Q_max: .2f}")

        # Plotting
        self._fig.canvas.flush_events()
        plt.show()

    def clear(self) -> None:
        """
        Clears the "updating" plot
        """
        self._replay = np.copy(self._maze)
        self._replay[self._maze >= 0] = 0
