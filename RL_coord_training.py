# ================= rl_train_coordinated_new_network.py =================

import os
import sys
import random
import numpy as np
import pandas as pd
import traci
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses

# ================== SUMO SETUP ==================
if 'SUMO_HOME' in os.environ:
    sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

NET_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.net.xml"
ROU_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.rou.xml"
ADD_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.add.xml"

# ================= TRAINING PARAMETERS =================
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

# ================= INTERSECTIONS =================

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

# ================= NEIGHBOR RELATIONSHIPS =================

NEIGHBORS = {

    "Node3": ["Node5"],

    "Node5": ["Node3", "Node7"],

    "Node7": ["Node5", "Node10"],

    "Node10": ["Node7"]
}


# ================= QUEUE FUNCTION =================

def total_queue(node):

    return sum(
        traci.edge.getLastStepHaltingNumber(edge)
        for edge in INTERSECTIONS[node]
    )


# ================= DQN AGENT =================

class DQNAgent:

    def __init__(self, input_dim):

        self.model = self.build_model(input_dim)

        self.target_model = self.build_model(input_dim)

        self.update_target_net()

        self.memory = []

        self.optimizer = optimizers.Adam(
            learning_rate=LEARNING_RATE
        )

        self.loss_fn = losses.MeanSquaredError()

    def build_model(self, input_dim):

        return models.Sequential([

            layers.Input(shape=(input_dim,)),

            layers.Dense(64, activation='relu'),

            layers.Dense(64, activation='relu'),

            layers.Dense(2, activation='linear')

        ])

    def update_target_net(self):

        self.target_model.set_weights(
            self.model.get_weights()
        )

    def remember(self, experience):

        if len(self.memory) >= MEMORY_SIZE:
            self.memory.pop(0)

        self.memory.append(experience)

    def act(self, state, epsilon):

        if np.random.rand() < epsilon:
            return random.randint(0, 1)

        q = self.model(
            tf.convert_to_tensor(
                [state],
                dtype=tf.float32
            )
        )

        return int(np.argmax(q.numpy()[0]))

    def replay(self):

        if len(self.memory) < BATCH_SIZE:
            return

        batch = random.sample(
            self.memory,
            BATCH_SIZE
        )

        states = np.array([b[0] for b in batch])

        actions = np.array([b[1] for b in batch])

        rewards = np.array([b[2] for b in batch])

        next_states = np.array([b[3] for b in batch])

        dones = np.array([b[4] for b in batch])

        next_q = np.max(
            self.target_model(next_states),
            axis=1
        )

        target = rewards + (
            (1 - dones) * GAMMA * next_q
        )

        with tf.GradientTape() as tape:

            q_vals = self.model(states)

            q_action = tf.reduce_sum(

                q_vals * tf.one_hot(actions, 2),

                axis=1
            )

            loss = self.loss_fn(
                target,
                q_action
            )

        grads = tape.gradient(
            loss,
            self.model.trainable_variables
        )

        self.optimizer.apply_gradients(
            zip(grads, self.model.trainable_variables)
        )


# ================= STATE FUNCTION =================

def get_state(node, timer):

    state = []

    # fixed-size lane queues

    for edge in INTERSECTIONS[node]:

        lane_count = traci.edge.getLaneNumber(edge)

        for i in range(3):

            if i < lane_count:

                lane_id = f"{edge}_{i}"

                try:

                    q = traci.lanearea.getLastStepVehicleNumber(
                        lane_id
                    )

                    if q is None:

                        q = traci.lane.getLastStepHaltingNumber(
                            lane_id
                        )

                except:
                    q = 0

                state.append(q)

            else:

                state.append(0)

    # phase one-hot

    phase_vec = [0] * 5

    p = traci.trafficlight.getPhase(node)

    if p < 5:
        phase_vec[p] = 1

    state += phase_vec

    # timer

    state.append(timer)

    # neighbor queues

    for nb in NEIGHBORS[node]:

        state.append(
            total_queue(nb)
        )

    return np.array(
        state,
        dtype=np.float32
    )


# ================= TRAIN LOOP =================

def run_training():

    print(
        f">>> Starting Coordinated RL Training..."
    )

    epsilon = EPSILON_START

    agents = None

    training_log = []

    for ep in range(1, EPISODES + 1):

        seed = random.randint(0, 10000)

        sumo_cmd = [

            os.path.join(
                os.environ['SUMO_HOME'],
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
            f"\n[TRAIN] Episode {ep}/{EPISODES}, "
            f"seed={seed}, epsilon={epsilon:.4f}"
        )

        traci.start(sumo_cmd)

        if agents is None:

            agents = {}

            for n in INTERSECTIONS:

                dim = len(get_state(n, 0))

                agents[n] = DQNAgent(dim)

        timers = {
            n: 0 for n in INTERSECTIONS
        }

        states = {
            n: get_state(n, 0)
            for n in INTERSECTIONS
        }

        last_ids = {
            n: set()
            for n in INTERSECTIONS
        }

        step = 0

        cycle_timer = 0

        total_reward = 0

        reward_steps = 0

        while traci.simulation.getTime() < SIM_DURATION:

            traci.simulationStep()

            step += 1

            cycle_timer += 1

            for n in timers:
                timers[n] += 1

            #  RL DECISION 

            if step % DELTA_T == 0:

                incoming = {}

                for n in INTERSECTIONS:

                    ids = set()

                    for e in INTERSECTIONS[n]:

                        for i in range(
                            traci.edge.getLaneNumber(e)
                        ):

                            ids.update(

                                traci.lane.getLastStepVehicleIDs(
                                    f"{e}_{i}"
                                )
                            )

                    incoming[n] = ids

                #  agent decisions 

                for n in INTERSECTIONS:

                    agent = agents[n]

                    state = states[n]

                    current_p = traci.trafficlight.getPhase(n)

                    total_phases = len(

                        traci.trafficlight
                        .getAllProgramLogics(n)[0]
                        .phases
                    )

                    action = 0

                    if timers[n] >= MIN_GREEN:

                        action = agent.act(
                            state,
                            epsilon
                        )

                        if action == 1:

                            traci.trafficlight.setPhase(

                                n,

                                (current_p + 1)
                                % total_phases
                            )

                            timers[n] = 0

                    #  Reward

                    passed = len(
                        last_ids[n] - incoming[n]
                    )

                    local_q = total_queue(n)

                    neighbor_q = sum(

                        total_queue(nb)

                        for nb in NEIGHBORS[n]
                    )

                    reward = (

                        passed

                        - 0.2 * local_q

                        - 0.1 * neighbor_q
                    )

                    total_reward += reward

                    reward_steps += 1

                    next_state = get_state(
                        n,
                        timers[n]
                    )

                    agent.remember(

                        (
                            state,
                            action,
                            reward,
                            next_state,
                            0
                        )
                    )

                    agent.replay()

                    states[n] = next_state

                    last_ids[n] = incoming[n]

            #  TARGET UPDATE 

            if cycle_timer >= CYCLE_LENGTH:

                for a in agents.values():
                    a.update_target_net()

                cycle_timer = 0

        traci.close()

        avg_reward = (

            total_reward / reward_steps

            if reward_steps else 0
        )

        print(

            f"[TRAIN] Episode {ep} completed. "

            f"Total reward={total_reward:.2f}, "

            f"Avg reward={avg_reward:.4f}"
        )

        training_log.append([

            ep,

            epsilon,

            total_reward,

            avg_reward
        ])

        # epsilon decay

        if epsilon > EPSILON_END:

            epsilon *= EPSILON_DECAY

            epsilon = max(
                epsilon,
                EPSILON_END
            )

    #  SAVE MODELS 

    print("\nSaving trained models...")

    for n, a in agents.items():

        a.model.save(

            f"rl_model_{n}.keras",

            include_optimizer=False
        )

        print(
            f"Saved rl_model_{n}.keras"
        )

    pd.DataFrame(

        training_log,

        columns=[
            "episode",
            "epsilon",
            "total_reward",
            "avg_reward"
        ]

    ).to_csv(

        "rl_training_log.csv",

        index=False
    )

    print("Training log saved.")


if __name__ == "__main__":

    run_training()