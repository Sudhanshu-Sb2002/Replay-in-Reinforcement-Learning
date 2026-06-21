from experiment import *
from plotter import *
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from mplite import TaskManager, Task
from copy import deepcopy

def run_with_visuals(exp_params: dict, agent_params: dict, key: list, plot_from: int) -> None:
    """
    Runs a single experiment and visualizes it in a video-like format
    """
    environment = MattarDawMaze()
    agent_params[key[0]][key[1]]['environment'] = environment
    agent_params[key[0]][key[1]]['plot_from'] = plot_from
    agent = None
    if key[0] == 'MF':
        agent = MFagent(**agent_params[key[0]][key[1]])
    elif key[0] == 'MB':
        agent = MBagent(**agent_params[key[0]][key[1]])
    print('Pre-training...')
    run_pre_training(exp_params=exp_params, environment=environment, agent=agent)
    print('\tDone.\nRunning experiment...')
    run_experiment(exp_params=exp_params, environment=environment, agent=agent,
                   replay_threshold=agent_params[key[0]][key[1]]['replay_threshold'])


def pretrain_run(exp_params: dict, environment: Environment, agent: RLagent, replay_threshold=None, replay_criteria='deltaQ'):
    """
    Runs a single experiment from pre-training to completion, and stores the corresponding data
    """
    run_pre_training(exp_params=exp_params, environment=environment, agent=agent)
    start = time.time()
    reward_rate,costs = run_experiment(exp_params=exp_params, environment=environment, agent=agent,
                                 replay_threshold=replay_threshold,replay_criteria=replay_criteria)
    run_time = time.time() - start
    return reward_rate,costs, run_time

def unpack_keys(key):
    k2=key[2] if len(key)>2 else None
    return f'{key[0]}_{key[1]}_{k2}' if k2 is not None else f'{key[0]}_{key[1]}', key[0],key[1],k2

def return_agent_params(agent_params, key, *, agent_k2_params=None):
    if len(key)>2:
        # add all entries from agent_K2_params
        params_copied = deepcopy(agent_params)
        for param_key in agent_k2_params.keys():
            params_copied[param_key] = agent_k2_params[param_key]
        return params_copied
    else:
        return agent_params
def run_in_parallel(exp_params: dict, agent_params: dict, keys: list, nr_of_runs: int,*,  agent_k2_params=None) -> None:
    """
    Runs nr_of_runs experiments for all agents specified and plots the corresponding reward rates.
    Uses parallel processing to speed it up
    # agent params is indexed by [agent_name][agent_type]
    # agent_k2_params is indexed by [agent_name][agent_type][k2] where k2 is the parameter that varies within the same agent type (e.g. replay type)
    """
    labels_=[unpack_keys(key)[0] for key in keys]
    reward_rates = {label: [] for label in labels_}
    costs= {label: [] for label in labels_}
    run_times = {label: [] for label in labels_}
    for key in keys:
        unpacked_key=unpack_keys(key)
        params_to_use=return_agent_params(agent_params[key[0]][key[1]],key,agent_k2_params=agent_k2_params[key[0]][key[1]][key[2]] if unpacked_key[3] is not None else None)
        print(f'Running {unpacked_key[0]}')
        tasks = []
        results = []
        for _ in range(nr_of_runs):
            environment = MattarDawMaze()
            params_to_use['environment'] = environment
            params_to_use['plot_from'] = None
            agent = None
            if key[0] == 'MF':
                agent = MFagent(**params_to_use)
            elif key[0] == 'MB':
                agent = MBagent(**params_to_use)
            replay_criteria=None if 'replay_criteria' not in params_to_use.keys() else params_to_use['replay_criteria']
# If you cannot execute code in parallel -------------------------------------------------------------------------------
#             results.append(pretrain_run(exp_params, environment, agent, agent_params[key[0]][key[1]]['replay_threshold']))
# ----------------------------------------------------------------------------------------------------------------------
# If you can execute code in parallel ----------------------------------------------------------------------------------
            ta = Task(pretrain_run, *(exp_params, environment, agent, params_to_use['replay_threshold'], replay_criteria), )
            tasks.append(ta)
        with TaskManager() as tm:
            results = tm.execute(tasks)
# ----------------------------------------------------------------------------------------------------------------------
        for res in results:
            reward_rates[unpacked_key[0]].append(res[0])
            costs[unpacked_key[0]].append(res[1])
            run_times[unpacked_key[0]].append(res[2])

    for label in labels_:
        print(f'Agent {label}: \t\t\t{np.mean(run_times[label])} sec')
    plot_reward_rates(reward_rates,costs)

    return


def main():
    # The experiment ---------------------------------------------------------------------------------------------------
    exp_params = {
        'nr_of_episodes': 50,  # ------------------- How many episodes we want to model
        'pre_training_steps': 10000,  # -------------- How many steps of pre-training are preformed before learning
        'obstruct_corridor': None  # ---------------- Leftover from the previous TP, used for the TolmanMaze environment
    }

    # The agents -------------------------------------------------------------------------------------------------------
    agent_params = {'MF': {}, 'MB': {}}
    agent_params['MF']['classic'] = {
        'gamma': 0.9,  # ---------------------------- The discount factor
        'epsilon': 0.05,  # ------------------------- For the epsilon-greedy action selection
        'alpha': 0.3,  # ---------------------------- The learning rate of the MF agent
        'replay_type': None,  # --------------------- The type of replay to be used
        'max_replay': 50,  # ------------------------ The number of replay staps allowed
        'replay_threshold': 0.001  # ---------------- The minimum change in Q-values eliciting a replay event
    }
    agent_params['MF']['random'] = agent_params['MF']['classic'].copy()
    agent_params['MF']['random']['replay_type'] = 'random'

    agent_params['MF']['forward'] = agent_params['MF']['classic'].copy()
    agent_params['MF']['forward']['replay_type'] = 'forward'

    agent_params['MF']['backward'] = agent_params['MF']['classic'].copy()
    agent_params['MF']['backward']['replay_type'] = 'backward'

    agent_params['MF']['prioritized'] = agent_params['MF']['classic'].copy()
    agent_params['MF']['prioritized']['replay_type'] = 'prioritized'

    agent_params['MB']['classic'] = {
        'gamma': 0.9,  # ---------------------------- The discount factor
        'epsilon': 0.05,  # ------------------------- For the epsilon-greedy action selection
        'theta': 0.001,  # -------------------------- The threshold of the MB agent
        'window_length': 10,  # --------------------- The window for the model learning (MB)
        'replay_type': None,  # --------------------- The type of replay to be used
        'max_replay': 50,  # ------------------------ The number of replay staps allowed
        'replay_threshold': 0.001  # ---------------- The minimum change in Q-values eliciting a replay event
    }
    agent_params['MB']['random'] = agent_params['MB']['classic'].copy()
    agent_params['MB']['random']['replay_type'] = 'random'

    agent_params['MB']['forward'] = agent_params['MB']['classic'].copy()
    agent_params['MB']['forward']['replay_type'] = 'forward'

    agent_params['MB']['backward'] = agent_params['MB']['classic'].copy()
    agent_params['MB']['backward']['replay_type'] = 'backward'

    agent_params['MB']['prioritized'] = agent_params['MB']['classic'].copy()
    agent_params['MB']['prioritized']['replay_type'] = 'prioritized'

    agent_params['MB']['predecessor'] = agent_params['MB']['classic'].copy()
    agent_params['MB']['predecessor']['replay_type'] = 'prioritized'
    agent_params['MB']['predecessor']['predecessors'] = True

    agent_params['MB']['trajectory'] = agent_params['MB']['classic'].copy()
    agent_params['MB']['trajectory']['replay_type'] = 'trajectory'

    # additional birectional MB agent
    agent_params['MB']['bidirectional'] = agent_params['MB']['classic'].copy()
    agent_params['MB']['bidirectional']['replay_type'] = 'bidirectional'
    agent_params['MB']['bidirectional']['predecessors'] = True  # combination of predecessor search and trajectory sweeping

    # Task 3 -----------------------------------------------------------------------------------------------------------
    agents_to_run = [
        ['MF', 'classic'],
        ['MF', 'random'],
        ['MF', 'forward'],
        ['MF', 'backward']  ,
        ['MF', 'prioritized']
    ]# what about mf doom
    run_in_parallel(exp_params=exp_params, agent_params=agent_params, keys=agents_to_run, nr_of_runs=100)
    # run_with_visuals(exp_params=exp_params, agent_params=agent_params, key=['MF', 'prioritized'], plot_from=1)

    # Task 4 -----------------------------------------------------------------------------------------------------------
    agents_to_run = [
        ['MB', 'bidirectional'],
        ['MB', 'classic'],
        ['MB', 'random'],
        ['MB', 'forward'],
        ['MB', 'backward'],
        ['MB', 'prioritized'],
        ['MB', 'predecessor'],
        ['MB', 'trajectory']
    ]
    run_in_parallel(exp_params=exp_params, agent_params=agent_params, keys=agents_to_run, nr_of_runs=100)

    # VARY EPSILON FOR EPSILON GREEDY
    level_3_agent_params={'MB':{'bidirectional':{}}}
    level_3_agent_params['MB']['bidirectional']['low_eps']={'epsilon':0.025}
    level_3_agent_params['MB']['bidirectional']['medium_eps']={'epsilon':0.05}
    level_3_agent_params['MB']['bidirectional']['high_eps']={'epsilon':0.1}
    agents_to_run = [
        ['MB', 'bidirectional','low_eps'],['MB', 'bidirectional','medium_eps'], ['MB', 'bidirectional','high_eps']]
    run_in_parallel(exp_params=exp_params, agent_params=agent_params, keys=agents_to_run, nr_of_runs=100,agent_k2_params=level_3_agent_params)

    # VARY BETAS FOR SOFTMAX action selection
    level_3_agent_params = {'MB': {'bidirectional': {}}}
    level_3_agent_params['MB']['bidirectional']['low_beta'] = {'beta': 5,'action_selection':'softmax'}
    level_3_agent_params['MB']['bidirectional']['medium_beta'] = {'beta': 10,'action_selection':'softmax'}
    level_3_agent_params['MB']['bidirectional']['high_beta'] = {'beta': 20,'action_selection':'softmax'}
    level_3_agent_params['MB']['bidirectional']['dual_beta'] = {'beta': 5, 'action_selection': 'softmax','dual_beta':True}
    agents_to_run = [
        ['MB', 'bidirectional', 'low_beta'], ['MB', 'bidirectional', 'medium_beta'], ['MB', 'bidirectional', 'high_beta'],
        ['MB', 'bidirectional', 'dual_beta']]
    run_in_parallel(exp_params=exp_params, agent_params=agent_params, keys=agents_to_run, nr_of_runs=100,agent_k2_params=level_3_agent_params)

    # VARY WHEN SEARCH IS TRIGGERED
    level_3_agent_params = {'MB': {'bidirectional': {}}}
    level_3_agent_params['MB']['bidirectional']['more_replay'] = {'beta': 10, 'action_selection': 'softmax', 'replay_threshold':0.00001}
    level_3_agent_params['MB']['bidirectional']['moderate_replay'] = {'beta': 10, 'action_selection': 'softmax', 'replay_threshold':0.001}
    level_3_agent_params['MB']['bidirectional']['less_replay'] = {'beta': 10, 'action_selection': 'softmax', 'replay_threshold':0.1}
    level_3_agent_params['MB']['bidirectional']['reward_replay'] = {'beta': 10, 'action_selection': 'softmax', 'replay_criteria':'reward'}
    agents_to_run = [['MB', 'bidirectional', 'more_replay'], ['MB', 'bidirectional', 'moderate_replay'],
        ['MB', 'bidirectional', 'less_replay'], ['MB', 'bidirectional', 'reward_replay']]
    run_in_parallel(exp_params=exp_params, agent_params=agent_params, keys=agents_to_run, nr_of_runs=100, agent_k2_params=level_3_agent_params)

    # vary level_3_agent_params['MB']['bidirectional']['replay_trigger']='reward_only' action_selection

# experiments: 1. vary when search is triggered (threshold vs reward only). 4. vary online vs offline betas
if __name__ == '__main__':
    main()
