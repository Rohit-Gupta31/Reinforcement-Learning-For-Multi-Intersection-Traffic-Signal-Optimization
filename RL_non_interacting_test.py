# ================= rl_test_non_coordinated_new_network.py =================

import os
import sys
import numpy as np
import pandas as pd
import traci
import tensorflow as tf
from tensorflow.keras import layers, models

#  Configuration

if 'SUMO_HOME' in os.environ:

    tools = os.path.join(
        os.environ['SUMO_HOME'],
        'tools'
    )

    sys.path.append(tools)

else:

    sys.exit(
        "Please declare environment variable 'SUMO_HOME'"
    )

NET_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.net.xml"

ROU_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.rou.xml"

ADD_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.add.xml"

#  OUTPUT FILES 

METRICS_FILE = "rl_metrics.csv"

PHASE_LOG_FILE = "rl_phase_log.csv"

TRAJECTORY_FILE = "rl_trajectories.csv"

HISTORY_FILE = "rl_phase_history.csv"

SUMMARY_FILE = "rl_summary_averages.csv"

SIM_DURATION = 3600

DELTA_T = 3

MIN_GREEN = 10

CYCLE_LENGTH = 90

EPSILON_TEST = 0.0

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

# ================= MAIN ROAD =================

MAIN_ROAD_EDGES = [

    "Node1_3_EB",

    "Node3_5_EB",

    "Node5_7_EB",

    "Node7_10_EB",

    "Node10_11_EB"
]

#  DQN AGENT 

class DQNAgent:

    def __init__(

        self,

        node_id,

        input_dim
    ):

        self.node_id = node_id

        self.action_dim = 2

        self.input_dim = input_dim

        self.model = self.build_model()

        self.target_model = self.build_model()

        self.update_target_net()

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

    def select_action(

        self,

        state,

        epsilon=0.0
    ):

        if np.random.rand() < epsilon:

            return np.random.randint(
                0,
                self.action_dim
            )

        q_values = self.model(

            tf.convert_to_tensor(
                [state],
                dtype=tf.float32
            )
        )

        return int(
            np.argmax(q_values.numpy()[0])
        )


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


#  SUMO TEST CONFIG 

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

    "--seed", "42"
]


#  RL TEST 

def run_rl_test():

    print(
        ">>> Running RL TEST "
        "(Non-Coordinated)"
    )

    traci.start(Sumo_config)

    #  LOAD MODELS 

    agents = {}

    for node in INTERSECTIONS:

        input_dim = (
            len(get_lane_ids(node))
            + 6
        )

        agent = DQNAgent(
            node,
            input_dim
        )

        weight_file = (
            f"rl_model_{node}.h5"
        )

        if not os.path.exists(weight_file):

            traci.close()

            raise FileNotFoundError(

                f"Missing model: "
                f"{weight_file}"
            )

        agent.model.load_weights(
            weight_file
        )

        agent.update_target_net()

        agents[node] = agent

        print(
            f"Loaded {weight_file}"
        )

    metric_data = []

    phase_data = []

    traj_data = []

    phase_history = []

    step = 0

    cycle_timer = 0

    cycle_count = 1

    phase_timers = {

        node: 0

        for node in INTERSECTIONS
    }

    logged_phases = {

        node: {}

        for node in INTERSECTIONS
    }

    cum_delay = {

        node: 0

        for node in INTERSECTIONS
    }

    cum_stops = {

        node: 0

        for node in INTERSECTIONS
    }

    total_stopped_seconds = {

        node: 0

        for node in INTERSECTIONS
    }

    total_cum_stops = {

        node: 0

        for node in INTERSECTIONS
    }

    total_vehicles_departed = 0

    states = {

        node: get_state(node, 0)

        for node in INTERSECTIONS
    }

    last_incoming_snapshot = {

        node: set()

        for node in INTERSECTIONS
    }

    halted_prev = {

        node: set()

        for node in INTERSECTIONS
    }

    EPS = 1e-6

    #  MAIN LOOP 

    while traci.simulation.getTime() < SIM_DURATION:

        traci.simulationStep()

        step += 1

        current_time = (
            traci.simulation.getTime()
        )

        cycle_timer += 1

        total_vehicles_departed += (

            traci.simulation
            .getDepartedNumber()
        )

        #  METRICS 

        for node in INTERSECTIONS:

            halted_now = set()

            for edge in INTERSECTIONS[node]:

                try:

                    lane_count = (
                        traci.edge.getLaneNumber(edge)
                    )

                except Exception:

                    lane_count = 0

                for i in range(lane_count):

                    lane_id = f"{edge}_{i}"

                    try:

                        for vid in (

                            traci.lane
                            .getLastStepVehicleIDs(
                                lane_id
                            )
                        ):

                            if (

                                traci.vehicle
                                .getSpeed(vid)
                                < 2.22
                            ):

                                halted_now.add(vid)

                    except Exception:
                        pass

            delay_increment = len(halted_now)

            cum_delay[node] += delay_increment

            total_stopped_seconds[node] += delay_increment

            new_stops = (

                halted_now
                - halted_prev[node]
            )

            stops_increment = len(new_stops)

            cum_stops[node] += stops_increment

            total_cum_stops[node] += stops_increment

            halted_prev[node] = halted_now

            phase_timers[node] += 1

            p = traci.trafficlight.getPhase(node)

            if p not in logged_phases[node]:

                logged_phases[node][p] = 0

            logged_phases[node][p] += 1.0

            phase_history.append({

                "time": current_time,

                "intersection": node,

                "phase": p
            })

        #  TRAJECTORIES 

        for v_id in traci.vehicle.getIDList():

            rid = traci.vehicle.getRoadID(v_id)

            if rid in MAIN_ROAD_EDGES:

                offset = 0

                if rid == "Node3_5_EB":

                    offset = 150.31

                elif rid == "Node5_7_EB":

                    offset = (
                        150.31
                        + 483.87
                    )

                elif rid == "Node7_10_EB":

                    offset = (
                        150.31
                        + 483.87
                        + 681.41
                    )

                elif rid == "Node10_11_EB":

                    offset = (
                        150.31
                        + 483.87
                        + 681.41
                        + 139.78
                    )

                traj_data.append({

                    "time": current_time,

                    "veh_id": v_id,

                    "edge": rid,

                    "dist": (

                        offset

                        + traci.vehicle
                        .getLanePosition(v_id)
                    )
                })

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

                    except Exception:

                        lane_count = 0

                    for i in range(lane_count):

                        lane_id = f"{edge}_{i}"

                        try:

                            ids.update(

                                traci.lane
                                .getLastStepVehicleIDs(
                                    lane_id
                                )
                            )

                        except Exception:
                            pass

                current_incoming[node] = ids

            for node in INTERSECTIONS:

                agent = agents[node]

                state = states[node]

                current_p = (

                    traci.trafficlight
                    .getPhase(node)
                )

                elapsed = (
                    phase_timers[node]
                )

                num_phases = len(

                    traci.trafficlight
                    .getAllProgramLogics(node)[0]
                    .phases
                )

                if elapsed >= MIN_GREEN:

                    action = agent.select_action(

                        state,

                        EPSILON_TEST
                    )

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

                q_sum = len(
                    halted_prev[node]
                )

                _ = passed / (
                    q_sum + EPS
                )

                last_incoming_snapshot[node] = (

                    current_incoming[node]
                )

                states[node] = get_state(

                    node,

                    phase_timers[node]
                )

        #  CYCLE LOGGING 

        if cycle_timer >= CYCLE_LENGTH:

            for node in INTERSECTIONS:

                metric_data.append({

                    "cycle": cycle_count,

                    "intersection": node,

                    "cum_delay": cum_delay[node],

                    "cum_stops": cum_stops[node]
                })

                for p_id, dur in (

                    logged_phases[node]
                    .items()
                ):

                    phase_data.append({

                        "cycle": cycle_count,

                        "intersection": node,

                        "phase": p_id,

                        "duration": dur
                    })

                logged_phases[node] = {}

                phase_timers[node] = 0

                agents[node].update_target_net()

            cycle_timer = 0

            cycle_count += 1

    traci.close()

    #  SUMMARY 

    for node in INTERSECTIONS:

        total_cum_stops[node] = (
            cum_stops[node]
        )

    print("=" * 50)

    print(

        f"RL TEST RESULTS "

        f"(Total Vehicles: "
        f"{total_vehicles_departed})"
    )

    summary_data = []

    for node in INTERSECTIONS:

        if total_vehicles_departed > 0:

            avg_delay = (

                total_stopped_seconds[node]

                / total_vehicles_departed
            )

            avg_stops = (

                total_cum_stops[node]

                / total_vehicles_departed
            )

        else:

            avg_delay = 0.0

            avg_stops = 0.0

        print(

            f"Intersection {node.upper()}: "

            f"TotalDelay="
            f"{total_stopped_seconds[node]} veh-s, "

            f"TotalStops="
            f"{total_cum_stops[node]}, "

            f"AvgDelay="
            f"{avg_delay:.3f} s/veh, "

            f"AvgStops="
            f"{avg_stops:.3f} /veh"
        )

        summary_data.append({

            "intersection": node,

            "total_stopped_time":
                total_stopped_seconds[node],

            "avg_stopped_delay_per_vehicle":
                avg_delay,

            "total_cum_stops":
                total_cum_stops[node],

            "avg_stops_per_vehicle":
                avg_stops
        })

    pd.DataFrame(metric_data).to_csv(
        METRICS_FILE,
        index=False
    )

    pd.DataFrame(phase_data).to_csv(
        PHASE_LOG_FILE,
        index=False
    )

    pd.DataFrame(traj_data).to_csv(
        TRAJECTORY_FILE,
        index=False
    )

    pd.DataFrame(phase_history).to_csv(
        HISTORY_FILE,
        index=False
    )

    pd.DataFrame(summary_data).to_csv(
        SUMMARY_FILE,
        index=False
    )

    print("\nRL Test done. Metrics saved.")

    print("=" * 50)


if __name__ == "__main__":

    run_rl_test()