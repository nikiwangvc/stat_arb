"""Read-only TWS connectivity probe for macOS, using the official ibapi 10.50."""

import signal
import sys

from ibapi.client import EClient
from ibapi.wrapper import EWrapper


class Probe(EWrapper, EClient):
    def __init__(self):
        EClient.__init__(self, self)
        self.accounts = None
        self.order_id = None

    def nextValidId(self, orderId):
        self.order_id = orderId

    def managedAccounts(self, accountsList):
        self.accounts = accountsList.strip()

    def msgLoopTmo(self):
        if self.accounts and self.order_id is not None:
            self.disconnect()

    def error(self, reqId, errorTime, errorCode, errorString, advancedOrderRejectJson=""):
        message = f"IBKR {errorCode} (request {reqId}): {errorString}"
        if errorCode in (2104, 2106, 2107, 2108, 2158):
            print(message, flush=True)
        else:
            raise RuntimeError(message)


def deadline(signum, frame):
    # Use RuntimeError because ibapi catches socket timeouts during the handshake.
    raise RuntimeError("Timed out after 10 seconds waiting for TWS on 127.0.0.1:7497.")


def main():
    probe = Probe()
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(10)
    try:
        probe.connect("127.0.0.1", 7497, clientId=71)
        if probe.isConnected():
            probe.run()
        if not probe.accounts or probe.order_id is None:
            raise RuntimeError("Connection closed before TWS supplied a managed account and initial order ID.")
        print(f"SUCCESS: managed accounts: {probe.accounts}, initial next valid order ID: {probe.order_id}")
        return 0
    except (RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        signal.alarm(0)
        probe.disconnect()


if __name__ == "__main__":
    sys.exit(main())
