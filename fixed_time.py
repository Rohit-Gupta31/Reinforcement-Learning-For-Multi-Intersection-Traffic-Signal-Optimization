import os
import sys
import pandas as pd
import traci


# CONFIGURATION

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

NET_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.net.xml"
ROU_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.rou.xml"
ADD_FILE = r"C:\Users\Rohit Gupta\Desktop\MTP2\RL.add.xml"


# OUTPUT FILES

METRICS_FILE = "fixed_time_metrics.csv"
PHASE_LOG_FILE = "fixed_time_phase_log.csv"
TRAJECTORY_FILE = "fixed_time_trajectories.csv"
SUMMARY_FILE = "fixed_time_summary_averages.csv"
HISTORY_FILE = "fixed_time_phase_history.csv"

SIM_DURATION = 3600


# MAIN CORRIDOR EDGES

MAIN_ROAD_EDGES = [
    "Node1_3_EB",
    "Node3_5_EB",
    "Node5_7_EB",
    "Node7_10_EB",
    "Node10_11_EB"
]


# INTERSECTIONS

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

# CYCLE LENGTHS

NODE_CYCLE_LENGTHS = {

    # Node3:
    "Node3": 180,

    # Node5:
    "Node5": 100,

    # Node7:
    "Node7": 100,

    # Node10:
    "Node10": 100
}

# SUMO CONFIG

Sumo_config = [
    os.path.join(os.environ.get('SUMO_HOME', ''), 'bin', 'sumo.exe'),

    "-n", NET_FILE,
    "-r", ROU_FILE,
    "--additional-files", ADD_FILE,

    "--step-length", "1.0",
    "--no-warnings", "true",
    "--start", "true",

    "--seed", "42",
    "--quit-on-end", "true"
]


# FIXED TIME SIMULATION

def run_fixed_time_final():

    print(">>> Running Fixed-Time Baseline (seed = 42)...")

    try:
        traci.start(Sumo_config)

    except Exception as e:
        print(f"Error starting SUMO: {e}")
        return

    metric_data = []
    phase_data = []
    traj_data = []
    phase_history = []

    node_cycle_timers = {node: 0 for node in INTERSECTIONS}
    node_cycle_counts = {node: 1 for node in INTERSECTIONS}

    logged_phases = {
        node: {} for node in INTERSECTIONS
    }

    # cumulative delay and stops
    cum_delay = {
        node: 0 for node in INTERSECTIONS
    }

    cum_stops = {
        node: 0 for node in INTERSECTIONS
    }

    total_stopped_seconds = {
        node: 0 for node in INTERSECTIONS
    }

    total_cum_stops = {
        node: 0 for node in INTERSECTIONS
    }

    total_vehicles_departed = 0

    halted_prev = {
        node: set() for node in INTERSECTIONS
    }

    # MAIN LOOP

    while traci.simulation.getTime() < SIM_DURATION:

        traci.simulationStep()

        current_time = traci.simulation.getTime()

        total_vehicles_departed += traci.simulation.getDepartedNumber()

        # cycle timers

        for node in INTERSECTIONS:
            node_cycle_timers[node] += 1

        # trajectories

        for v_id in traci.vehicle.getIDList():

            rid = traci.vehicle.getRoadID(v_id)

            if rid in MAIN_ROAD_EDGES:

                offset = 0

                if rid == "Node3_5_EB":
                    offset = 150

                elif rid == "Node5_7_EB":
                    offset = 150 + 484

                elif rid == "Node7_10_EB":
                    offset = 150 + 484 + 681

                elif rid == "Node10_11_EB":
                    offset = 150 + 484 + 681 + 140

                traj_data.append({

                    "time": current_time,
                    "veh_id": v_id,
                    "edge": rid,

                    "dist": (
                        offset
                        + traci.vehicle.getLanePosition(v_id)
                    )
                })

        # metrics and phase history

        for node in INTERSECTIONS:

            halted_now = set()

            # halted vehicles

            for edge in INTERSECTIONS[node]:

                try:
                    lane_count = traci.edge.getLaneNumber(edge)

                except Exception:
                    lane_count = 0

                for i in range(lane_count):

                    lane_id = f"{edge}_{i}"

                    try:

                        for vid in traci.lane.getLastStepVehicleIDs(lane_id):

                            if traci.vehicle.getSpeed(vid) < 2.22:
                                halted_now.add(vid)

                    except Exception:
                        pass

            # cumulative delay

            delay_increment = len(halted_now)

            cum_delay[node] += delay_increment
            total_stopped_seconds[node] += delay_increment

            # cumulative stops

            new_stops = halted_now - halted_prev[node]

            stops_increment = len(new_stops)

            cum_stops[node] += stops_increment
            total_cum_stops[node] += stops_increment

            halted_prev[node] = halted_now

            # phase logging

            p = traci.trafficlight.getPhase(node)

            if p not in logged_phases[node]:
                logged_phases[node][p] = 0

            logged_phases[node][p] += 1.0

            phase_history.append({

                "time": current_time,
                "intersection": node,
                "phase": p
            })

            # cycle based logging

            if node_cycle_timers[node] >= NODE_CYCLE_LENGTHS[node]:

                metric_data.append({

                    "cycle": node_cycle_counts[node],
                    "intersection": node,

                    "cum_delay": cum_delay[node],
                    "cum_stops": cum_stops[node]
                })

                for p_id, dur in logged_phases[node].items():

                    phase_data.append({

                        "cycle": node_cycle_counts[node],
                        "intersection": node,

                        "phase": p_id,
                        "duration": dur
                    })

                logged_phases[node] = {}

                node_cycle_timers[node] = 0

                node_cycle_counts[node] += 1

    # CLOSE SIMULATION

    traci.close()

    # SAVE FILES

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

    print("Fixed-Time Done. Plot + history files saved.")

    # FINAL SUMMARY

    print("=" * 60)

    print(
        f"FINAL FIXED-TIME RESULTS "
        f"(Total Vehicles: {total_vehicles_departed})"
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

            f"{node.upper()}: "
            f"TotalDelay={total_stopped_seconds[node]} veh-s, "
            f"TotalStops={total_cum_stops[node]}, "
            f"AvgDelay={avg_delay:.3f} s/veh, "
            f"AvgStops={avg_stops:.3f} /veh"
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

    pd.DataFrame(summary_data).to_csv(
        SUMMARY_FILE,
        index=False
    )

    print(f"Averages saved to: {SUMMARY_FILE}")

    print("=" * 60)



if __name__ == "__main__":

    run_fixed_time_final()