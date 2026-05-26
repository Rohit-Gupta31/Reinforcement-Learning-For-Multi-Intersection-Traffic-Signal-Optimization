# ================= rl_train_non_coordinated_new_network.py =================

import os
import sys
import random
import numpy as np
import pandas as pd
import traci
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses

#  SUMO SETUP 

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

NET_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.net.xml"
ROU_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.rou.xml"
ADD_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.add.xml"

#  TRAINING PARAMETERS 

EPISODES = 60

SIM_DURATION = 3600

LEARNING_RATE = 0.0003

DELTA_T = 3

BATCH_SIZE = 32

MEMORY_SIZE = 5000

GAMMA = 0.95

EPSILON_START = 1.0

EPSILON_END = 0.01

EPSILON_DECAY = 0.920

MIN_GREEN = 10

CYCLE_LENGTH = 90

#  INTERSECTIONS 

INTERSECTIONS = {

    "Node3": [
        "Node1_3_EB",
        "Node3_2_NB",
        "Node3_4_SB",
        "Node3_5_WB"
    ],

    "Node5": [
        "Node3_5_EB",
        "Node5_6_SB",
        "Node5_7_WB"
    ],

    "Node7": [
        "Node5_7_EB",
        "Node7_8_SB",
        "Node7_10_WB"
    ],

    "Node10": [
        "Node7_10_EB",
        "Node10_9_NB",
        "Node10_11_WB"
    ]
}

#  DQN AGENT 

class DQNAgent:

    def __init__(self, node_id, input_dim):

        self.node_id = node_id

        self.action_dim = 2

        self.input_dim = input_dim

        self.model = self.build_model()

        self.target_model = self.build_model()

        self.update_target_net()

        self.memory_states = []

        self.memory_actions = []

        self.memory_rewards = []

        self.memory_next_states = []

        self.memory_dones = []

        self.optimizer = optimizers.Adam(
            learning_rate=LEARNING_RATE
        )

        self.loss_fn = losses.MeanSquaredError()

    def build_model(self):

        model = models.Sequential([

            layers.Input(
                shape=(self.input_dim,)
            ),

            layers.Dense(
                64,
                activation='relu'
            ),

            layers.Dense(
                64,
                activation='relu'
            ),

            layers.Dense(
                self.action_dim,
                activation='linear'
            )
        ])

        return model

    def update_target_net(self):

        self.target_model.set_weights(
            self.model.get_weights()
        )

    def remember(

        self,

        state,

        action,

        reward,

        next_state,

        done
    ):

        if len(self.memory_states) >= MEMORY_SIZE:

            self.memory_states.pop(0)

            self.memory_actions.pop(0)

            self.memory_rewards.pop(0)

            self.memory_next_states.pop(0)

            self.memory_dones.pop(0)

        self.memory_states.append(state)

        self.memory_actions.append(action)

        self.memory_rewards.append(reward)

        self.memory_next_states.append(next_state)

        self.memory_dones.append(done)

    def select_action(

        self,

        state,

        epsilon
    ):

        if np.random.rand() < epsilon:

            return random.randint(0, 1)

        q_values = self.model(

            tf.convert_to_tensor(
                [state],
                dtype=tf.float32
            )
        )

        return int(
            np.argmax(q_values.numpy()[0])
        )

    def replay(self):

        if len(self.memory_states) < BATCH_SIZE:
            return

        indices = np.random.choice(

            len(self.memory_states),

            BATCH_SIZE,

            replace=False
        )

        batch_states = np.array([
            self.memory_states[i]
            for i in indices
        ])

        batch_actions = np.array([
            self.memory_actions[i]
            for i in indices
        ])

        batch_rewards = np.array([

            self.memory_rewards[i]

            for i in indices

        ], dtype=np.float32)

        batch_next_states = np.array([

            self.memory_next_states[i]

            for i in indices
        ])

        batch_dones = np.array([

            self.memory_dones[i]

            for i in indices

        ], dtype=np.float32)

        with tf.GradientTape() as tape:

            curr_Q_all = self.model(
                batch_states
            )

            curr_Q = tf.gather_nd(

                curr_Q_all,

                tf.stack([

                    tf.range(
                        BATCH_SIZE,
                        dtype=tf.int32
                    ),

                    tf.convert_to_tensor(
                        batch_actions,
                        dtype=tf.int32
                    )

                ], axis=1)
            )

            next_q_values = self.target_model(
                batch_next_states
            )

            max_next_q = tf.reduce_max(
                next_q_values,
                axis=1
            )

            expected_Q = (

                batch_rewards

                + (1.0 - batch_dones)

                * GAMMA

                * max_next_q
            )

            loss = self.loss_fn(
                expected_Q,
                curr_Q
            )

        grads = tape.gradient(

            loss,

            self.model.trainable_variables
        )

        self.optimizer.apply_gradients(

            zip(
                grads,
                self.model.trainable_variables
            )
        )

    def save_model(self, filename):

        self.model.save(filename)


#  HELPERS 

def get_lane_ids(node_id):

    lanes = []

    for edge in INTERSECTIONS[node_id]:

        for i in range(3):

            lanes.append(f"{edge}_{i}")

    return lanes


def get_state(node_id, phase_timer):

    q_vector = []

    for edge in INTERSECTIONS[node_id]:

        actual_lane_count = (
            traci.edge.getLaneNumber(edge)
        )

        for i in range(3):

            if i < actual_lane_count:

                lane_id = f"{edge}_{i}"

                try:

                    q = traci.lanearea.getLastStepVehicleNumber(
                        lane_id
                    )

                    if q is None:

                        q = traci.lane.getLastStepHaltingNumber(
                            lane_id
                        )

                    q_vector.append(q)

                except Exception:

                    q_vector.append(0)

            else:

                q_vector.append(0)

    p_vector = [0] * 5

    phase_idx = traci.trafficlight.getPhase(
        node_id
    )

    if phase_idx < 5:

        p_vector[phase_idx] = 1

    return np.array(

        q_vector

        + p_vector

        + [phase_timer],

        dtype=np.float32
    )


#  MAIN TRAIN LOOP 

def run_rl_train():

    print(
        f">>> Starting Non-Coordinated RL Training..."
    )

    agents = None

    epsilon = EPSILON_START

    training_log = []

    for episode in range(1, EPISODES + 1):

        seed = random.randint(0, 10000)

        Sumo_config = [

            os.path.join(

                os.environ.get(
                    'SUMO_HOME',
                    ''
                ),

                'bin',

                'sumo.exe'
            ),

            "-n", NET_FILE,

            "-r", ROU_FILE,

            "--additional-files", ADD_FILE,

            "--step-length", "1.0",

            "--no-warnings", "true",

            "--start", "true",

            "--quit-on-end", "true",

            "--seed", str(seed)
        ]

        print(

            f"\n[TRAIN] Episode {episode}/{EPISODES}, "

            f"seed={seed}, epsilon={epsilon:.4f}"
        )

        traci.start(Sumo_config)

        if agents is None:

            agents = {}

            for node in INTERSECTIONS:

                agents[node] = DQNAgent(

                    node,

                    len(get_lane_ids(node)) + 6
                )

        step = 0

        cycle_timer = 0

        phase_timers = {

            node: 0
            for node in INTERSECTIONS
        }

        states = {

            node: get_state(node, 0)

            for node in INTERSECTIONS
        }

        last_incoming_snapshot = {

            node: set()

            for node in INTERSECTIONS
        }

        episode_reward_sum = 0.0

        episode_reward_steps = 0

        while traci.simulation.getTime() < SIM_DURATION:

            traci.simulationStep()

            step += 1

            cycle_timer += 1

            for node in INTERSECTIONS:
                phase_timers[node] += 1

            #  RL DECISIONS 

            if step % DELTA_T == 0:

                current_incoming = {}

                for node in INTERSECTIONS:

                    ids = set()

                    for edge in INTERSECTIONS[node]:

                        try:

                            lane_count = (
                                traci.edge.getLaneNumber(edge)
                            )

                            for i in range(lane_count):

                                try:

                                    ids.update(

                                        traci.lane
                                        .getLastStepVehicleIDs(
                                            f"{edge}_{i}"
                                        )
                                    )

                                except Exception:
                                    pass

                        except Exception:
                            pass

                    current_incoming[node] = ids

                for node in INTERSECTIONS:

                    agent = agents[node]

                    state = states[node]

                    current_p = (
                        traci.trafficlight.getPhase(node)
                    )

                    elapsed = phase_timers[node]

                    num_phases = len(

                        traci.trafficlight
                        .getAllProgramLogics(node)[0]
                        .phases
                    )

                    action = 0

                    can_decide = False

                    if elapsed >= MIN_GREEN:

                        action = agent.select_action(

                            state,

                            epsilon
                        )

                        can_decide = True

                        if action == 1:

                            traci.trafficlight.setPhase(

                                node,

                                (current_p + 1)
                                % num_phases
                            )

                            phase_timers[node] = 0

                    passed = len(

                        last_incoming_snapshot[node]

                        - current_incoming[node]
                    )

                    q_sum = sum([

                        traci.edge.getLastStepHaltingNumber(e)

                        for e in INTERSECTIONS[node]
                    ])

                    stopped_now = q_sum

                    reward = (

                        passed

                        - 0.2 * stopped_now
                    )

                    last_incoming_snapshot[node] = (
                        current_incoming[node]
                    )

                    episode_reward_sum += reward

                    episode_reward_steps += 1

                    if can_decide:

                        next_state = get_state(

                            node,

                            phase_timers[node]
                        )

                        agent.remember(

                            state,

                            action,

                            reward,

                            next_state,

                            0
                        )

                        agent.replay()

                        states[node] = next_state

                    else:

                        states[node] = get_state(

                            node,

                            phase_timers[node]
                        )

            #  TARGET UPDATE 

            if cycle_timer >= CYCLE_LENGTH:

                for node in INTERSECTIONS:

                    agents[node].update_target_net()

                cycle_timer = 0

        traci.close()

        avg_reward = (

            episode_reward_sum

            / episode_reward_steps

            if episode_reward_steps > 0 else 0.0
        )

        print(

            f"[TRAIN] Episode {episode} completed. "

            f"Total reward = {episode_reward_sum:.4f}, "

            f"Avg reward/decision = {avg_reward:.6f}"
        )

        training_log.append({

            "episode": episode,

            "epsilon": epsilon,

            "total_reward": episode_reward_sum,

            "avg_reward_per_decision": avg_reward,

            "reward_steps": episode_reward_steps
        })

        # epsilon decay

        if epsilon > EPSILON_END:

            epsilon *= EPSILON_DECAY

            if epsilon < EPSILON_END:

                epsilon = EPSILON_END

    #  SAVE MODELS 

    print("\n>>> Saving models...")

    for node, agent in agents.items():

        fname = f"rl_model_{node}.h5"

        agent.save_model(fname)

        print(f"Saved {fname}")

    df_log = pd.DataFrame(training_log)

    df_log.to_csv(

        "rl_training_log.csv",

        index=False
    )

    print(
        "Training log saved."
    )


if __name__ == "__main__":

    run_rl_train()