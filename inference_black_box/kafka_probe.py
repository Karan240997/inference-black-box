"""Optional same-host Kafka -> SQLite replay check with a deliberate crash.

Use an isolated local development broker. The command creates and deletes one
random disposable topic. No production broker, cloud services, or GPU required.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

from .journal import ReceiptJournal, encode
from .replay import make_scenario, run, snapshot


def read_committed(client, tp):
    from confluent_kafka import KafkaError, KafkaException

    cooldown = time.monotonic() + 12
    transient = {KafkaError.COORDINATOR_LOAD_IN_PROGRESS, KafkaError.COORDINATOR_NOT_AVAILABLE,
                 KafkaError.NOT_COORDINATOR, KafkaError._WAIT_COORD}
    while True:
        try:
            (record,) = client.committed([tp], timeout=5)
            return record.offset
        except KafkaException as e:
            if e.args[0].code() not in transient or time.monotonic() >= cooldown:
                raise
            time.sleep(0.25)


def consume(args):
    from confluent_kafka import Consumer, TopicPartition

    journal = ReceiptJournal(args.database)
    client = Consumer({
        "bootstrap.servers": args.bootstrap,
        "group.id": args.group,
        "enable.auto.commit": False,
        "enable.auto.offset.store": False,
        "auto.offset.reset": "earliest",
    })
    try:
        tp = TopicPartition(args.topic, 0)
        start = max(0, read_committed(client, tp))
        client.assign([TopicPartition(args.topic, 0, start)])
        batch = []
        stop = time.monotonic() + 25
        while time.monotonic() < stop and start + len(batch) < args.end:
            msg = client.poll(0.5)
            if msg is None:
                continue
            if msg.error():
                raise RuntimeError(msg.error())
            offset = msg.offset()
            if offset != start + len(batch):
                raise RuntimeError(f"unexpected gap or offset order at {offset}")
            batch.append((offset, msg.value()))
        if start + len(batch) != args.end:
            raise RuntimeError("did not receive expected complete batch")
        counts = journal.append(batch)
        report = {"read_from": start, "durable_next_offset": args.end, **counts}
        if args.crash:
            print(json.dumps(report), flush=True)
            os._exit(77)
        client.commit(offsets=[TopicPartition(args.topic, 0, args.end)], asynchronous=False)
        after = read_committed(client, tp)
        if after != args.end:
            raise RuntimeError("broker did not confirm committed offset")
        print(json.dumps({**report, "broker_next_offset": after}))
    finally:
        client.close()


def check(args):
    from confluent_kafka import Producer
    from confluent_kafka.admin import AdminClient, NewTopic

    if not re.fullmatch(r"127\.0\.0\.1:[0-9]{1,5}", args.bootstrap):
        raise ValueError("use an isolated broker at 127.0.0.1")
    suffix = uuid.uuid4().hex[:16]
    topic, group = f"inference-demo-{suffix}", f"inference-check-{suffix}"
    admin = AdminClient({"bootstrap.servers": args.bootstrap})
    admin.create_topics([NewTopic(topic, 1, 1)], request_timeout=15)[topic].result(20)
    try:
        scenario = make_scenario("worker_loss")
        events = list(run(scenario, "deadline"))
        # The second logical event arrives before its triggering offer. No
        # snapshot is published before the complete range has been accepted.
        wire = [events[1], events[0], *events[2:], events[0]]
        errors = []
        producer = Producer({"bootstrap.servers": args.bootstrap, "enable.idempotence": True})
        for event in wire:
            producer.produce(topic, value=encode(event), partition=0,
                             on_delivery=lambda err, msg: errors.append(err) if err else None)
        if producer.flush(15) or errors:
            raise RuntimeError(f"producer delivery failure: {errors}")

        with tempfile.TemporaryDirectory(prefix="inference-journal-") as tmp:
            path = Path(tmp) / "replay.sqlite"
            base = [sys.executable, "-m", "inference_black_box.kafka_probe", "consume",
                    "--bootstrap", args.bootstrap, "--topic", topic, "--group", group, "--database", str(path)]
            first = subprocess.run(
                base + ["--end", "5"], capture_output=True, text=True, timeout=55, check=True
            )
            first_report = json.loads(first.stdout)
            if first_report["broker_next_offset"] != 5:
                raise RuntimeError("initial probe commit did not reach offset 5")
            crash = subprocess.run(
                base + ["--end", "12", "--crash"], capture_output=True, text=True, timeout=40, check=False
            )
            if crash.returncode != 77:
                raise RuntimeError(f"crash phase failed unexpectedly: {crash.stdout} {crash.stderr}")
            crash_report = json.loads(crash.stdout)
            journal = ReceiptJournal(path)
            if len(journal.read_prefix(12)) != 12:
                raise RuntimeError("crashed worker did not leave a durable prefix")
            replay = subprocess.run(
                base + ["--end", str(len(wire))], capture_output=True, text=True, timeout=40, check=True
            )
            replay_report = json.loads(replay.stdout)
            if replay_report["read_from"] != 5 or replay_report["repeated_offsets"] != 7:
                raise RuntimeError("broker skipped the unacknowledged duplicates")
            if replay_report["logical_events"] != len(events) - 12:
                raise RuntimeError("fresh transport duplicate inflated logical events")
            recovered = journal.read_prefix(len(wire))
            projected = snapshot(scenario.requests, recovered, scenario.cutoff_ms)
            if projected != snapshot(scenario.requests, events, scenario.cutoff_ms):
                raise RuntimeError("Kafka delivery altered replay result")
            print(json.dumps({
                "status": "passed", "failure": "consumer_exit_after_database_commit_before_offset_ack",
                "total_transport_receipts": len(wire), "total_logical_events": len(recovered),
                "first": first_report, "crash": crash_report, "recovery": replay_report, "metrics": projected["metrics"],
            }, indent=2))
    finally:
        admin.delete_topics([topic], request_timeout=10)[topic].result(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    probe = modes.add_parser("check")
    probe.add_argument("--bootstrap", default="127.0.0.1:9092")
    child = modes.add_parser("consume", help=argparse.SUPPRESS)
    child.add_argument("--bootstrap", required=True)
    child.add_argument("--database", type=Path, required=True)
    child.add_argument("--topic", required=True)
    child.add_argument("--group", required=True)
    child.add_argument("--end", type=int, required=True)
    child.add_argument("--crash", action="store_true")
    options = parser.parse_args()
    if not re.fullmatch(r"127\.0\.0\.1:[0-9]{1,5}", options.bootstrap):
        parser.error("use an isolated local broker at 127.0.0.1")
    (check if options.command == "check" else consume)(options)


if __name__ == "__main__":
    main()
