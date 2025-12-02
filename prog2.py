"""
CSMA/CA and RTS/CTS simplified simulator
File: csma_rts_simulation.py
Created for: CS528 Programming Assignment #2

How to use:
- This single-file simulator runs 3 scenarios (1,5,10 nodes) with and without RTS/CTS.
- It saves results to /mnt/data/results.csv, a plot at /mnt/data/throughput_delay.png, and a log at /mnt/data/sim_log.txt
- Run in a Python 3 environment with matplotlib and pandas installed.

Notes / simplifications:
- Discrete-time loop with 1 microsecond resolution (SIM_TIME_S governs run length).
- Simple collision detection using propagation window; RTS/CTS handshake approximated to schedule data when RTS succeeds.
- Backoff is slot-based with SLOT_US resolution; CW doubles on collision, reset on success.
- This is a teaching / assignment-quality simulator. For publication-grade experiments a proper event-driven simulator is preferred.

Outputs: results.csv (throughput, avg delay), throughput_delay.png (bar chart), sim_log.txt (text log).
"""

import random
import math
from collections import deque
import pandas as pd
import matplotlib.pyplot as plt
import os

random.seed(1)

# Constants (microseconds)
US = 1
MS = 1000 * US
SIM_TIME_S = 1.0  # simulation time in seconds
SIM_TIME_US = int(SIM_TIME_S * 1e6)
STEP_US = 1  # time-step in microseconds

PROPAGATION_US = 3  # propagation time
DATA_TX_US = 150  # data transmission time ~150 microseconds
RTS_TX_US = 3     # RTS transmission time ~3 microseconds
CTS_TX_US = 3     # CTS tx time
INTER_PACKET_MS = 5  # nodes generate a new packet every 5 ms
INTER_PACKET_US = INTER_PACKET_MS * MS
PACKET_SIZE_BYTES = 1024
DATA_RATE_MBPS = 54  # for reporting only

# Backoff parameters
CW_MIN = 4  # minimum contention window (in slots)
SLOT_US = 9  # typical slot time (we'll use 9 us for 802.11a/g)
MAX_RETRIES = 5

OUTPUT_DIR = "."
os.makedirs(OUTPUT_DIR, exist_ok=True)

class Packet:
    def __init__(self, gen_time_us, src_id):
        self.gen_time_us = gen_time_us
        self.src_id = src_id
        self.retries = 0

class Node:
    def __init__(self, node_id, ap, use_rts_cts=False):
        self.id = node_id
        self.ap = ap
        self.use_rts_cts = use_rts_cts
        self.queue = deque()
        self.next_packet_time = 0
        self.backoff_slots = None
        self.cw = CW_MIN
        self.transmitting = False
        self.tx_end_time = 0
        self.current_packet = None

    def generate_packets(self, now_us):
        # generate new packet every INTER_PACKET_US
        while self.next_packet_time <= now_us:
            pkt = Packet(self.next_packet_time, self.id)
            self.queue.append(pkt)
            self.next_packet_time += INTER_PACKET_US

    def sense_channel_idle(self, now_us):
        return self.ap.is_channel_idle(now_us)

    def choose_backoff(self):
        slots = random.randint(0, self.cw)
        self.backoff_slots = slots
        return slots * SLOT_US

    def decrement_backoff(self):
        if self.backoff_slots is None:
            return
        if self.backoff_slots > 0:
            self.backoff_slots -= 1

class AccessPoint:
    def __init__(self):
        self.current_transmitters = {}  # id -> tx_end_time (ids can be ints for nodes)
        self.collision_node_list = set()
        self.received_packets = 0
        self.bytes_received = 0
        self.received_delays = []

    def is_channel_idle(self, now_us):
        for end_t in self.current_transmitters.values():
            if end_t > now_us - PROPAGATION_US:
                return False
        return True

    def start_transmission(self, node_id, now_us, tx_duration_us):
        # register start: node_id can be int
        self.current_transmitters[node_id] = now_us + tx_duration_us
        # detect collisions: if any other transmitter overlaps within propagation window
        for other_id, other_end in list(self.current_transmitters.items()):
            if other_id == node_id:
                continue
            other_start = other_end - tx_duration_us
            this_start = now_us
            if abs(other_start - this_start) <= PROPAGATION_US:
                if isinstance(node_id, int) and isinstance(other_id, int):
                    self.collision_node_list.add(node_id)
                    self.collision_node_list.add(other_id)

    def end_transmissions_up_to(self, now_us):
        ended = []
        for nid, end_t in list(self.current_transmitters.items()):
            if end_t <= now_us:
                ended.append(nid)
                del self.current_transmitters[nid]
        return ended

    def report_received(self, pkt, now_us):
        self.received_packets += 1
        self.bytes_received += PACKET_SIZE_BYTES
        delay_ms = (now_us - pkt.gen_time_us) / 1000.0
        self.received_delays.append(delay_ms)

def run_simulation(num_nodes, use_rts_cts=False, sim_time_us=SIM_TIME_US):
    print(f"\n--- Simulation start: nodes={num_nodes}, RTS/CTS={use_rts_cts} ---")
    ap = AccessPoint()
    nodes = [Node(i, ap, use_rts_cts) for i in range(num_nodes)]
    for n in nodes:
        n.next_packet_time = 0  # start generating immediately

    now_us = 0

    total_generated = 0

    next_slot_time = 0

    while now_us < sim_time_us:
        for n in nodes:
            n.generate_packets(now_us)

        # end transmissions that finish now
        ended = ap.end_transmissions_up_to(now_us)
        for nid in ended:
            if isinstance(nid, int):
                node = nodes[nid]
                if nid in ap.collision_node_list:
                    if node.current_packet:
                        node.current_packet.retries += 1
                        if node.current_packet.retries > MAX_RETRIES:
                            node.current_packet = None
                    node.cw = min(node.cw * 2, 1024)
                else:
                    if node.current_packet:
                        ap.report_received(node.current_packet, now_us)
                        node.current_packet = None
                        node.cw = CW_MIN
                node.transmitting = False

        if ended:
            ap.collision_node_list.clear()

        # Slot backoff decrement
        if now_us >= next_slot_time:
            for n in nodes:
                if n.backoff_slots is not None and n.backoff_slots > 0:
                    n.decrement_backoff()
            next_slot_time += SLOT_US

        # Node access attempts
        for n in nodes:
            if n.transmitting:
                continue
            if n.current_packet is None and len(n.queue) > 0:
                n.current_packet = n.queue.popleft()
                total_generated += 1
                if not n.sense_channel_idle(now_us):
                    n.choose_backoff()
                else:
                    if n.backoff_slots is None:
                        n.choose_backoff()

            # start if backoff zero
            if n.current_packet and n.backoff_slots == 0:
                if not n.sense_channel_idle(now_us):
                    n.cw = min(n.cw * 2, 1024)
                    n.choose_backoff()
                    continue
                # begin transmission
                if n.use_rts_cts:
                    n.transmitting = True
                    rts_duration = RTS_TX_US
                    n.tx_end_time = now_us + rts_duration
                    ap.start_transmission(n.id, now_us, rts_duration)
                else:
                    n.transmitting = True
                    data_duration = DATA_TX_US
                    n.tx_end_time = now_us + data_duration
                    ap.start_transmission(n.id, now_us, data_duration)
                n.backoff_slots = None

        # schedule data after RTS if RTS succeeded
        for n in nodes:
            if n.use_rts_cts and n.current_packet and (not n.transmitting) and (n.tx_end_time <= now_us):
                if n.id in ap.collision_node_list:
                    continue
                data_start = now_us + CTS_TX_US + PROPAGATION_US
                data_end = data_start + DATA_TX_US
                n.transmitting = True
                n.tx_end_time = data_end
                ap.start_transmission(n.id, data_start, DATA_TX_US)
                n.backoff_slots = None

        now_us += STEP_US

    # finalize
    ap.end_transmissions_up_to(sim_time_us + 10)

    duration_s = sim_time_us / 1e6
    throughput_mbps = (ap.bytes_received * 8) / (duration_s * 1e6)  # in Mbps
    avg_delay_ms = sum(ap.received_delays) / len(ap.received_delays) if ap.received_delays else 0.0

    print(f"Generated packets (approx): {total_generated}")
    print(f"Successful packets: {ap.received_packets}")
    print(f"Bytes received: {ap.bytes_received}")
    print(f"Throughput: {throughput_mbps:.3f} Mbps")
    print(f"Average delay: {avg_delay_ms:.3f} ms\n")

    return {
        "nodes": num_nodes,
        "rts_cts": use_rts_cts,
        "throughput_mbps": throughput_mbps,
        "avg_delay_ms": avg_delay_ms,
        "generated_pkts": total_generated,
        "successful_pkts": ap.received_packets
    }

if __name__ == '__main__':
    results = []
    for use_rts in [False, True]:
        for n_nodes in [1, 5, 10]:
            res = run_simulation(n_nodes, use_rts_cts=use_rts, sim_time_us=SIM_TIME_US)
            results.append(res)

    df = pd.DataFrame(results)
    csv_path = os.path.join(OUTPUT_DIR, "results.csv")
    df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12,4))
    x_labels = ["1 node", "5 nodes", "10 nodes"]
    x = range(len(x_labels))
    throughput_no = [r["throughput_mbps"] for r in results if not r["rts_cts"]]
    throughput_rts = [r["throughput_mbps"] for r in results if r["rts_cts"]]
    ax[0].bar([i-0.15 for i in x], throughput_no, width=0.3, label="CSMA/CA")
    ax[0].bar([i+0.15 for i in x], throughput_rts, width=0.3, label="RTS/CTS")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(x_labels)
    ax[0].set_title("Throughput (Mbps)")
    ax[0].legend()

    delay_no = [r["avg_delay_ms"] for r in results if not r["rts_cts"]]
    delay_rts = [r["avg_delay_ms"] for r in results if r["rts_cts"]]
    ax[1].bar([i-0.15 for i in x], delay_no, width=0.3, label="CSMA/CA")
    ax[1].bar([i+0.15 for i in x], delay_rts, width=0.3, label="RTS/CTS")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(x_labels)
    ax[1].set_title("Average Packet Delay (ms)")
    ax[1].legend()

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "throughput_delay.png")
    plt.savefig(plot_path)
    plt.close(fig)

    print("Simulation complete. Results saved to:")
    print(csv_path)
    print(plot_path)

    print("\n--- Simulation end ---")