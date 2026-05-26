# ================= rl_test_coordinated_new_network.py =================

import os
import sys
import numpy as np
import pandas as pd
import traci
import tensorflow as tf
from tensorflow.keras.models import load_model

# SUMO SETUP

if 'SUMO_HOME' in os.environ:
    sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

NET_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.net.xml"
ROU_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.rou.xml"
ADD_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.add.xml"

SIM_DURATION = 3600

DELTA_T = 3

MIN_GREEN = 10

CYCLE_LENGTH = 90

#  OUTPUT FILES 

METRICS_FILE = "rl_metrics_coord.csv"

PHASE_LOG_FILE = "rl_phase_log_coord.csv"

TRAJECTORY_FILE = "rl_trajectories_coord.csv"

HISTORY_FILE = "rl_phase_history_coord.csv"

SUMMARY_FILE = "rl_summary_averages_coord.csv"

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

#  MAIN CORRIDOR 

MAIN_ROAD_EDGES = [

    "Node1_3_EB",

    "Node3_5_EB",

    "Node5_7_EB",

    "Node7_10_EB",

    "Node10_11_EB"
]

#  DISTANCE OFFSETS 

EDGE_OFFSET = {

    "Node1_3_EB": 0,

    "Node3_5_EB": 150.31,

    "Node5_7_EB": 150.31 + 483.87,

    "Node7_10_EB": 150.31 + 483.87 + 681.41,

    "Node10_11_EB":
        150.31 + 483.87 + 681.41 + 139.78
}

#  COORDINATION 

NEIGHBORS = {

    "Node3": ["Node5"],

    "Node5": ["Node3", "Node7"],

    "Node7": ["Node5", "Node10"],

    "Node10": ["Node7"]
}


def total_queue(node):

    return sum(

        traci.edge.getLastStepHaltingNumber(e)

        for e in INTERSECTIONS[node]
    )


def get_state(node, timer):

    state = []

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

    phase_vec = [0] * 5

    p = traci.trafficlight.getPhase(node)

    if p < 5:
        phase_vec[p] = 1

    state += phase_vec

    state.append(timer)

    for nb in NEIGHBORS[node]:

        state.append(total_queue(nb))

    return np.array(
        state,
        dtype=np.float32
    )


#  RL TEST 

def run_rl_test():

    print(
        ">>> Running RL TEST "
        "(Coordinated Control)"
    )

    sumo_cmd = [

        os.path.join(
            os.environ['SUMO_HOME'],
            'bin',
            'sumo.exe'
        ),

        "-n", NET_FILE,

        "-r", ROU_FILE,

        "--additional-files", ADD_FILE,

        "--start", "true",

        "--quit-on-end", "true",

        "--seed", "42",

        "--no-warnings", "true"
    ]

    traci.start(sumo_cmd)

    #  LOAD MODELS 

    models_dict = {}

    for node in INTERSECTIONS:

        path = f"rl_model_{node}.keras"

        models_dict[node] = load_model(
            path,
            compile=False
        )

        print("Loaded", path)

    metric_data = []

    phase_data = []

    traj_data = []

    phase_history = []

    phase_timers = {
        n: 0 for n in INTERSECTIONS
    }

    logged_phases = {
        n: {} for n in INTERSECTIONS
    }

    cum_delay = {
        n: 0 for n in INTERSECTIONS
    }

    cum_stops = {
        n: 0 for n in INTERSECTIONS
    }

    halted_prev = {
        n: set() for n in INTERSECTIONS
    }

    total_stopped_seconds = {
        n: 0 for n in INTERSECTIONS
    }

    total_cum_stops = {
        n: 0 for n in INTERSECTIONS
    }

    total_departed = 0

    states = {
        n: get_state(n, 0)
        for n in INTERSECTIONS
    }

    step = 0

    cycle_timer = 0

    cycle_count = 1

    #  MAIN LOOP 

    while traci.simulation.getTime() < SIM_DURATION:

        traci.simulationStep()

        step += 1

        cycle_timer += 1

        t = traci.simulation.getTime()

        total_departed += (
            traci.simulation.getDepartedNumber()
        )

        # ================= METRICS =================

        for node in INTERSECTIONS:

            halted_now = set()

            for edge in INTERSECTIONS[node]:

                for i in range(
                    traci.edge.getLaneNumber(edge)
                ):

                    lane = f"{edge}_{i}"

                    for vid in traci.lane.getLastStepVehicleIDs(lane):

                        if traci.vehicle.getSpeed(vid) < 2.22:
                            halted_now.add(vid)

            delay_inc = len(halted_now)

            cum_delay[node] += delay_inc

            total_stopped_seconds[node] += delay_inc

            new_stops = halted_now - halted_prev[node]

            cum_stops[node] += len(new_stops)

            total_cum_stops[node] += len(new_stops)

            halted_prev[node] = halted_now

            phase_timers[node] += 1

            p = traci.trafficlight.getPhase(node)

            logged_phases[node][p] = (

                logged_phases[node].get(p, 0)

                + 1
            )

            phase_history.append({

                "time": t,

                "intersection": node,

                "phase": p
            })

        #  TRAJECTORIES 

        for vid in traci.vehicle.getIDList():

            edge = traci.vehicle.getRoadID(vid)

            if edge in MAIN_ROAD_EDGES:

                pos = traci.vehicle.getLanePosition(vid)

                traj_data.append({

                    "time": t,

                    "veh_id": vid,

                    "edge": edge,

                    "dist": EDGE_OFFSET[edge] + pos
                })

        # ================= RL CONTROL =================

        if step % DELTA_T == 0:

            for node in INTERSECTIONS:

                if phase_timers[node] >= MIN_GREEN:

                    q_vals = models_dict[node](

                        tf.convert_to_tensor(
                            [states[node]],
                            dtype=tf.float32
                        )
                    )

                    action = int(
                        np.argmax(q_vals.numpy()[0])
                    )

                    if action == 1:

                        p = traci.trafficlight.getPhase(node)

                        total = len(

                            traci.trafficlight
                            .getAllProgramLogics(node)[0]
                            .phases
                        )

                        traci.trafficlight.setPhase(

                            node,

                            (p + 1) % total
                        )

                        phase_timers[node] = 0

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

                for pid, dur in logged_phases[node].items():

                    phase_data.append({

                        "cycle": cycle_count,

                        "intersection": node,

                        "phase": pid,

                        "duration": dur
                    })

                logged_phases[node] = {}

                phase_timers[node] = 0

            cycle_timer = 0

            cycle_count += 1

    traci.close()

    #  SUMMARY 

    summary_data = []

    print("\n===== RL RESULTS =====")

    for node in INTERSECTIONS:

        total_delay = total_stopped_seconds[node]

        total_stops = total_cum_stops[node]

        avg_delay = total_delay / max(total_departed, 1)

        avg_stops = total_stops / max(total_departed, 1)

        print(

            node,

            "TotalDelay:", total_delay,

            "TotalStops:", total_stops,

            "AvgDelay:", round(avg_delay, 2),

            "AvgStops:", round(avg_stops, 2)
        )

        summary_data.append({

            "intersection": node,

            "total_delay": total_delay,

            "total_stops": total_stops,

            "avg_delay": avg_delay,

            "avg_stops": avg_stops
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

    print("\n RL test completed & logs saved.")


if __name__ == "__main__":

    run_rl_test()