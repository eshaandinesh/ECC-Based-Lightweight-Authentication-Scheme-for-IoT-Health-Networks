#!/usr/bin/env python3
"""
===========================================================================
 ECC-Based Lightweight Authentication Scheme
 for IoT Networks in Health Information Systems
===========================================================================

 Architecture:
   Layer 1 - IoT Data Collection & ECC Key Generation (Client)
   Layer 2 - Communication Gateway & ECDH Key Exchange
   Layer 3 - Medical Server, Encrypted Database, Authorised Access

 Protocol:
   Phase 1 - Registration  (M1 message)
   Phase 2 - 4-Step Mutual Authentication (ECDH handshake -> Session Key)
   Post-Auth - AES-256 encrypted patient data transmission

 Dependencies:
   pip install cryptography matplotlib numpy
===========================================================================
"""

import os
import sys
import copy
import json
import time
import random
import hashlib
import secrets
import logging
from datetime import datetime
from typing import Tuple, Dict, List, Optional, Any

# ── Cryptographic back-end ─────────────────────────────────────────────
from cryptography.hazmat.primitives.asymmetric import ec, rsa, padding
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend

# ── Numerical / plotting ──────────────────────────────────────────────
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ======================================================================
#                        CONFIGURATION
# ======================================================================
class Config:
    """Global constants for the entire system."""
    ECC_CURVE       = ec.SECP256R1()       # NIST P-256
    RSA_KEY_SIZE    = 3072                  # equivalent security level
    AES_KEY_BYTES   = 32                    # 256 bits
    GCM_IV_BYTES    = 12                    # recommended for AES-GCM
    TIMESTAMP_DELTA = 30.0                  # delta-T (seconds)
    HASH_ALG        = hashes.SHA256()
    BENCH_ITERATIONS = 100
    BENCH_RSA_ITERS  = 20                   # RSA keygen is slow


# ======================================================================
#                     LOGGING HELPERS
# ======================================================================
logger = logging.getLogger("ECC_IoT_Auth")
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(message)s"))
if not logger.handlers:
    logger.addHandler(_handler)

_quiet = False  # toggled during benchmarks


def log(msg: str):
    if not _quiet:
        logger.info(msg)


# ======================================================================
#                   CRYPTOGRAPHIC UTILITIES
# ======================================================================
class CryptoUtils:
    """Low-level helpers used across all layers."""

    @staticmethod
    def sha256(*parts) -> bytes:
        """SHA-256 over the concatenation of arbitrary byte/string/int parts."""
        h = hashlib.sha256()
        for p in parts:
            if isinstance(p, bytes):
                h.update(p)
            elif isinstance(p, str):
                h.update(p.encode("utf-8"))
            elif isinstance(p, (int, float)):
                h.update(str(p).encode("utf-8"))
            else:
                h.update(str(p).encode("utf-8"))
        return h.digest()

    @staticmethod
    def xor_bytes(a: bytes, b: bytes) -> bytes:
        """Byte-wise XOR (length = min of the two)."""
        n = min(len(a), len(b))
        return bytes(x ^ y for x, y in zip(a[:n], b[:n]))

    @staticmethod
    def timestamp() -> float:
        return time.time()

    @staticmethod
    def fresh(t_recv: float, t_now: float,
              delta: float = Config.TIMESTAMP_DELTA) -> bool:
        """|t_now - t_recv| < delta-T"""
        return abs(t_now - t_recv) < delta

    @staticmethod
    def rand_bytes(n: int = 32) -> bytes:
        return secrets.token_bytes(n)

    @staticmethod
    def derive_aes_key(ikm: bytes) -> bytes:
        """HKDF-SHA256 -> 256-bit AES key."""
        return HKDF(
            algorithm=hashes.SHA256(),
            length=Config.AES_KEY_BYTES,
            salt=None,
            info=b"ecc-iot-health-sk",
            backend=default_backend(),
        ).derive(ikm)


# ======================================================================
#                      ECC KEY PAIR  (NIST P-256)
# ======================================================================
class ECCKeyPair:
    """Elliptic-curve key pair on the NIST P-256 curve.
       y^2 = x^3 + ax + b   with generator point G.
    """

    def __init__(self):
        self.private_key = None
        self.public_key  = None
        self.gen_time    = 0.0

    def generate(self) -> float:
        t0 = time.perf_counter()
        self.private_key = ec.generate_private_key(
            Config.ECC_CURVE, default_backend()
        )
        self.public_key = self.private_key.public_key()
        self.gen_time = time.perf_counter() - t0
        return self.gen_time

    def pub_bytes(self) -> bytes:
        return self.public_key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def priv_bytes(self) -> bytes:
        return self.private_key.private_bytes(
            serialization.Encoding.DER,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )

    def ecdh(self, peer_pub) -> bytes:
        """Compute ECDH shared secret with a peer's public key object."""
        return self.private_key.exchange(ec.ECDH(), peer_pub)

    @property
    def bits(self) -> int:
        return self.private_key.key_size


# ======================================================================
#                      RSA KEY PAIR  (for benchmarking only)
# ======================================================================
class RSAKeyPair:
    """RSA-3072 key pair (comparison baseline)."""

    def __init__(self):
        self.private_key = None
        self.public_key  = None
        self.gen_time    = 0.0

    def generate(self) -> float:
        t0 = time.perf_counter()
        self.private_key = rsa.generate_private_key(
            65537, Config.RSA_KEY_SIZE, default_backend()
        )
        self.public_key = self.private_key.public_key()
        self.gen_time = time.perf_counter() - t0
        return self.gen_time

    def encrypt(self, pt: bytes) -> bytes:
        return self.public_key.encrypt(
            pt,
            padding.OAEP(
                mgf=padding.MGF1(hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None,
            ),
        )

    def decrypt(self, ct: bytes) -> bytes:
        return self.private_key.decrypt(
            ct,
            padding.OAEP(
                mgf=padding.MGF1(hashes.SHA256()),
                algorithm=hashes.SHA256(),
                label=None,
            ),
        )

    @property
    def bits(self) -> int:
        return self.private_key.key_size

    def pub_bytes(self) -> bytes:
        return self.public_key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def priv_bytes(self) -> bytes:
        return self.private_key.private_bytes(
            serialization.Encoding.DER,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )


# ======================================================================
#                      AES-256-GCM CIPHER
# ======================================================================
class AES256GCM:
    """Authenticated encryption for patient data (post-authentication)."""

    def __init__(self, key: bytes):
        if len(key) != Config.AES_KEY_BYTES:
            key = CryptoUtils.derive_aes_key(key)
        self.key = key

    def encrypt(self, plaintext: str) -> Tuple[bytes, bytes, bytes]:
        """Returns (ciphertext, iv, tag)."""
        iv = os.urandom(Config.GCM_IV_BYTES)
        enc = Cipher(
            algorithms.AES(self.key), modes.GCM(iv), default_backend()
        ).encryptor()
        ct = enc.update(plaintext.encode("utf-8")) + enc.finalize()
        return ct, iv, enc.tag

    def decrypt(self, ct: bytes, iv: bytes, tag: bytes) -> str:
        dec = Cipher(
            algorithms.AES(self.key), modes.GCM(iv, tag), default_backend()
        ).decryptor()
        pt = dec.update(ct) + dec.finalize()
        return pt.decode("utf-8")


# ======================================================================
#      LAYER 1  -  IoT CLIENT  (Sensor / Patient Device)
# ======================================================================
class IoTClient:
    """
    Represents an IoT patient device with:
      * ECC-256 key generation
      * Registration (Phase 1)
      * 4-step mutual authentication (Phase 2)
      * AES-256 data encryption
    """

    def __init__(self, client_id: str):
        self.id            = client_id
        self.keys          = ECCKeyPair()
        self.session_key   = None
        self.cipher        = None
        self.registered    = False
        self.authenticated = False

        # Internal auth state
        self._rc    = None
        self._r1    = None
        self._C1    = None
        self._C2    = None
        self._C3    = None
        self._shared = None    # ECDH shared secret (never transmitted)
        self._T1    = None

        gt = self.keys.generate()
        log(f"  [Client {self.id}] ECC-256 key pair generated  "
            f"({gt * 1000:.2f} ms)")

    # ─────────────── PHASE 1: REGISTRATION ────────────────────────────
    def create_registration_msg(self, pre_shared_K: bytes) -> Dict:
        """
        M1_reg = {IDc, rc, Tc1, D1, pub_key}
        D1 = h(IDc || rc || K)
        """
        self._rc = CryptoUtils.rand_bytes()
        Tc1      = CryptoUtils.timestamp()
        D1       = CryptoUtils.sha256(self.id, self._rc, pre_shared_K)
        pub      = self.keys.pub_bytes()
        msg = dict(IDc=self.id, rc=self._rc, Tc1=Tc1, D1=D1, pub_key=pub)
        log(f"  [Client {self.id}] Registration M1 created   "
            f"T={Tc1:.2f}")
        return msg

    def handle_reg_response(self, resp: Dict) -> bool:
        if resp.get("status") == "registered":
            self.registered = True
            log(f"  [Client {self.id}] Registration confirmed "
                f"\u2713")
            return True
        log(f"  [Client {self.id}] Registration FAILED")
        return False

    # ─────────────── PHASE 2: 4-STEP AUTHENTICATION ──────────────────
    def auth_step1(self, server_pub) -> Dict:
        """
        Step 1 -> M1_auth = {T1, C1, C2, C3, client_id}

        C1 = r1  XOR  H(shared_secret, 'C1')
        C2 = r1  XOR  H(shared_secret, 'C2')
        C3 = H(C1 || C2)

        shared_secret = ECDH(client_priv, server_pub)
        No private key is ever transmitted.
        """
        self._r1     = CryptoUtils.rand_bytes()
        self._shared = self.keys.ecdh(server_pub)

        self._C1 = CryptoUtils.xor_bytes(
            self._r1, CryptoUtils.sha256(self._shared, b"C1"))
        self._C2 = CryptoUtils.xor_bytes(
            self._r1, CryptoUtils.sha256(self._shared, b"C2"))
        self._C3 = CryptoUtils.sha256(self._C1, self._C2)
        self._T1 = CryptoUtils.timestamp()

        m = dict(T1=self._T1, C1=self._C1, C2=self._C2,
                 C3=self._C3, client_id=self.id)
        log(f"  [Client {self.id}] Step 1 -> M1 sent   "
            f"T1={self._T1:.4f}")
        return m

    def auth_step3(self, M2: Dict) -> Optional[Dict]:
        """
        Receive M2 = {T2, C4, server_id}.
        Derive SK on client side, compute C8, verify C4 == C8.
        Send M3 = {T3, C5, client_id}.
        """
        T2 = M2["T2"]
        C4 = M2["C4"]
        T3 = CryptoUtils.timestamp()

        # Timestamp freshness check
        if not CryptoUtils.fresh(T2, T3):
            log(f"  [Client {self.id}] Step 3: FAIL - stale timestamp")
            return None

        # Derive session key on client side using ECDH shared secret
        K_client  = CryptoUtils.sha256(self._shared, self._r1)
        SK_client = CryptoUtils.sha256(K_client, self.id)

        # C8 must match C4 (proves server has same shared secret)
        C8 = CryptoUtils.sha256(SK_client, self._C1, str(T2))

        if C4 != C8:
            log(f"  [Client {self.id}] Step 3: FAIL - C4 != C8 "
                f"(server identity not verified)")
            return None

        # C5 for server to verify client
        C5 = CryptoUtils.sha256(SK_client, self._C2, str(T3))

        # Store for final step
        self._SK_client = SK_client
        self._C4 = C4
        self._C8 = C8

        m = dict(T3=T3, C5=C5, client_id=self.id)
        log(f"  [Client {self.id}] Step 3 -> M3 sent   "
            f"T3={T3:.4f}  C4==C8 \u2713")
        return m

    def auth_finalize(self, M4: Dict) -> bool:
        """
        Step 4 final: receive M4 = {T4, status}.
        If status == authenticated, session key is set.
        """
        T4 = M4["T4"]
        if not CryptoUtils.fresh(T4, CryptoUtils.timestamp()):
            log(f"  [Client {self.id}] Step 4: FAIL - stale timestamp")
            return False

        if M4.get("status") == "authenticated":
            self.session_key   = self._SK_client
            self.cipher        = AES256GCM(self.session_key)
            self.authenticated = True
            log(f"  [Client {self.id}] Step 4: Session key SET  "
                f"\u2713  Auth COMPLETE")
            return True

        log(f"  [Client {self.id}] Step 4: Auth FAILED")
        return False

    # ─────────────── DATA OPERATIONS ──────────────────────────────────
    def encrypt_data(self, data: Dict) -> Optional[Dict]:
        if not self.authenticated or self.cipher is None:
            log(f"  [Client {self.id}] Cannot encrypt - not authenticated")
            return None
        pt = json.dumps(data)
        ct, iv, tag = self.cipher.encrypt(pt)
        return dict(client_id=self.id, ciphertext=ct,
                    iv=iv, tag=tag, ts=CryptoUtils.timestamp())

    def sensor_reading(self) -> Dict:
        """Simulate wearable sensor data (HR / BP / Temp / SpO2)."""
        return {
            "patient_id":   self.id,
            "heart_rate":   random.randint(60, 100),
            "bp_systolic":  random.randint(110, 140),
            "bp_diastolic": random.randint(70, 90),
            "body_temp":    round(random.uniform(36.1, 37.5), 1),
            "spo2":         random.randint(95, 100),
            "recorded_at":  datetime.now().isoformat(),
        }


# ======================================================================
#             LAYER 3  -  MEDICAL DATA SERVER
# ======================================================================
class MedicalServer:
    """
    Cloud/hospital server that:
      * Registers IoT clients (stores client public key)
      * Runs 4-step mutual authentication using ECDH
      * Stores AES-256 encrypted patient records
      * Provides access to authorised healthcare providers
    """

    def __init__(self, server_id: str):
        self.id       = server_id
        self.keys     = ECCKeyPair()
        self.clients  = {}        # IDc -> {rc, pub, ...}
        self.sk_store = {}        # IDc -> session key
        self.ciphers  = {}        # IDc -> AES256GCM
        self.enc_db   = {}        # IDc -> [encrypted records]
        self._auth    = {}        # IDc -> transient auth state

        gt = self.keys.generate()
        log(f"  [Server {self.id}] ECC-256 key pair generated  "
            f"({gt * 1000:.2f} ms)")

    # ─────────────── PHASE 1: REGISTRATION ────────────────────────────
    def register(self, M1: Dict, pre_shared_K: bytes) -> Dict:
        """
        Verify D1 = h(IDc || rc || K), store client credentials.
        """
        IDc       = M1["IDc"]
        rc        = M1["rc"]
        Tc1       = M1["Tc1"]
        D1        = M1["D1"]
        pub_bytes = M1["pub_key"]

        # Freshness check
        if not CryptoUtils.fresh(Tc1, CryptoUtils.timestamp()):
            log(f"  [Server {self.id}] Reg FAIL: stale timestamp  ({IDc})")
            return dict(status="failed", reason="timestamp")

        # Hash verification
        D1_check = CryptoUtils.sha256(IDc, rc, pre_shared_K)
        if D1 != D1_check:
            log(f"  [Server {self.id}] Reg FAIL: hash mismatch  ({IDc})")
            return dict(status="failed", reason="hash_mismatch")

        # Deserialise and store client public key
        pub = serialization.load_der_public_key(pub_bytes, default_backend())

        self.clients[IDc] = dict(
            rc=rc,
            pub=pub,           # <-- stored for ECDH verification in auth
            ts=CryptoUtils.timestamp(),
        )

        log(f"  [Server {self.id}] Client {IDc} registered  \u2713")
        return dict(status="registered",
                    server_pub=self.keys.pub_bytes())

    # ─────────────── PHASE 2: 4-STEP AUTHENTICATION ──────────────────
    def auth_step2(self, M1: Dict) -> Optional[Dict]:
        """
        Receive M1 = {T1, C1, C2, C3, client_id}.

        Server independently computes:
          shared_secret = ECDH(server_priv, client_registered_pub)

        Then extracts r1 from C1 and C2 using shared_secret.
        If they don't match, a MITM substituted keys -> REJECT.

        Derives K, SKa, C4.
        Returns M2 = {T2, C4, server_id}.
        """
        cid = M1["client_id"]
        T1  = M1["T1"]
        C1  = M1["C1"]
        C2  = M1["C2"]
        C3  = M1["C3"]
        T2  = CryptoUtils.timestamp()

        # Timestamp freshness
        if not CryptoUtils.fresh(T1, T2):
            log(f"  [Server {self.id}] Step 2: FAIL - stale T1")
            return None

        # Client must be registered
        if cid not in self.clients:
            log(f"  [Server {self.id}] Step 2: FAIL - unknown client {cid}")
            return None

        # Verify C3 = H(C1 || C2)
        if CryptoUtils.sha256(C1, C2) != C3:
            log(f"  [Server {self.id}] Step 2: FAIL - C3 mismatch")
            return None

        # ── KEY STEP: server computes ECDH with registered client pub ──
        client_pub     = self.clients[cid]["pub"]
        shared_server  = self.keys.ecdh(client_pub)

        # Extract r1 from C1 and C2 independently
        r1_from_C1 = CryptoUtils.xor_bytes(
            C1, CryptoUtils.sha256(shared_server, b"C1"))
        r1_from_C2 = CryptoUtils.xor_bytes(
            C2, CryptoUtils.sha256(shared_server, b"C2"))

        # ── MITM DETECTION ──
        # If attacker substituted server's public key, the client's
        # shared_secret differs from the server's shared_secret.
        # Therefore r1 extracted from C1 will NOT equal r1 from C2.
        if r1_from_C1 != r1_from_C2:
            log(f"  [Server {self.id}] Step 2: FAIL - r1 mismatch  "
                f"(MITM DETECTED)")
            return None

        r1 = r1_from_C1

        # Derive shared key K and session key SKa
        K   = CryptoUtils.sha256(shared_server, r1)
        SKa = CryptoUtils.sha256(K, cid)
        C4  = CryptoUtils.sha256(SKa, C1, str(T2))

        # Store transient auth state
        self._auth[cid] = dict(
            shared=shared_server, r1=r1, K=K, SKa=SKa,
            C1=C1, C2=C2, T2=T2,
        )

        m = dict(T2=T2, C4=C4, server_id=self.id)
        log(f"  [Server {self.id}] Step 2 -> M2 sent   "
            f"T2={T2:.4f}")
        return m

    def auth_step4(self, M3: Dict) -> Optional[Dict]:
        """
        Receive M3 = {T3, C5, client_id}.
        Verify C5.  If OK -> session key stored, return M4.
        """
        cid = M3["client_id"]
        T3  = M3["T3"]
        C5  = M3["C5"]
        T4  = CryptoUtils.timestamp()

        # Timestamp freshness
        if not CryptoUtils.fresh(T3, T4):
            log(f"  [Server {self.id}] Step 4: FAIL - stale T3")
            return None

        st = self._auth.get(cid)
        if st is None:
            log(f"  [Server {self.id}] Step 4: FAIL - no auth state "
                f"for {cid}")
            return None

        # Verify C5
        C5_check = CryptoUtils.sha256(st["SKa"], st["C2"], str(T3))
        if C5 != C5_check:
            log(f"  [Server {self.id}] Step 4: FAIL - C5 mismatch")
            return None

        # Session key established on server side
        self.sk_store[cid] = st["SKa"]
        self.ciphers[cid]  = AES256GCM(st["SKa"])

        log(f"  [Server {self.id}] Step 4 -> M4 sent   "
            f"Auth COMPLETE \u2713")
        return dict(T4=T4, status="authenticated", server_id=self.id)

    # ─────────────── DATA OPERATIONS ──────────────────────────────────
    def store_record(self, enc: Dict) -> bool:
        cid = enc["client_id"]
        if cid not in self.sk_store:
            log(f"  [Server {self.id}] No session key for {cid}")
            return False
        self.enc_db.setdefault(cid, []).append(enc)
        log(f"  [Server {self.id}] Record stored for {cid}  "
            f"(total {len(self.enc_db[cid])})")
        return True

    def read_record(self, cid: str, idx: int = -1) -> Optional[Dict]:
        ciph = self.ciphers.get(cid)
        recs = self.enc_db.get(cid, [])
        if not ciph or not recs:
            return None
        r = recs[idx]
        return json.loads(
            ciph.decrypt(r["ciphertext"], r["iv"], r["tag"]))


# ======================================================================
#             LAYER 2  -  GATEWAY  (Routes & Relays)
# ======================================================================
class Gateway:
    """Access-point / router that relays messages between L1 and L3."""

    def __init__(self, gw_id: str):
        self.id = gw_id
        self.log_entries: List[Dict] = []

    def relay(self, msg: Dict, src: str, dst: str) -> Dict:
        self.log_entries.append(dict(
            ts=CryptoUtils.timestamp(),
            src=src,
            dst=dst,
            size_bytes=len(str(msg)),
        ))
        return msg  # transparent pass-through

    @property
    def stats(self) -> Dict:
        return dict(total=len(self.log_entries),
                    entries=self.log_entries)


# ======================================================================
#              COMPLETE AUTHENTICATION HELPER
# ======================================================================
def run_full_auth(client: IoTClient, server: MedicalServer,
                  gateway: Optional[Gateway] = None,
                  verbose: bool = True) -> bool:
    """
    Run the complete 4-step mutual authentication handshake.
    Returns True if authentication succeeds.
    """
    srv_pub = server.keys.public_key

    # Step 1: Client -> Server
    M1 = client.auth_step1(srv_pub)
    if gateway:
        M1 = gateway.relay(M1, client.id, server.id)

    # Step 2: Server processes M1, sends M2
    M2 = server.auth_step2(M1)
    if M2 is None:
        return False
    if gateway:
        M2 = gateway.relay(M2, server.id, client.id)

    # Step 3: Client processes M2, sends M3
    M3 = client.auth_step3(M2)
    if M3 is None:
        return False
    if gateway:
        M3 = gateway.relay(M3, client.id, server.id)

    # Step 4: Server processes M3, sends M4
    M4 = server.auth_step4(M3)
    if M4 is None:
        return False
    if gateway:
        M4 = gateway.relay(M4, server.id, client.id)

    # Final verification on client
    return client.auth_finalize(M4)


# ======================================================================
#                    ATTACK SIMULATOR
# ======================================================================
class AttackSimulator:
    """Demonstrate resistance to replay, MITM, impersonation, tampering."""

    @staticmethod
    def replay_attack() -> bool:
        """Replay a captured M1 after the freshness window expires."""
        log("\n  [ATTACK] -- Replay Attack --")
        K = CryptoUtils.rand_bytes()
        c = IoTClient("replay_victim")
        s = MedicalServer("srv")
        r = s.register(c.create_registration_msg(K), K)
        c.handle_reg_response(r)

        # Client creates legitimate M1
        M1 = c.auth_step1(s.keys.public_key)

        # Attacker captures M1 and replays it with an expired timestamp
        old = copy.deepcopy(M1)
        old["T1"] -= Config.TIMESTAMP_DELTA + 10
        log("  [Attacker] Replaying M1 with stale timestamp ...")
        result = s.auth_step2(old)
        ok = result is None
        log(f"  [Result]  {'BLOCKED \u2713' if ok else 'NOT blocked \u2717'}")
        return ok

    @staticmethod
    def mitm_attack() -> bool:
        """
        Man-in-the-Middle: attacker substitutes its own ECC public key
        so that the client performs ECDH with the wrong key.

        The server independently computes ECDH with the client's
        *registered* public key.  Since the shared secrets differ,
        the r1 extracted from C1 and C2 will NOT match -> Step 2 REJECTS.
        """
        log("\n  [ATTACK] -- Man-in-the-Middle Attack --")
        K = CryptoUtils.rand_bytes()
        c = IoTClient("mitm_victim")
        s = MedicalServer("srv")

        # Attacker generates its own key pair
        att = ECCKeyPair()
        att.generate()

        # Normal registration (server stores client's real public key)
        r = s.register(c.create_registration_msg(K), K)
        c.handle_reg_response(r)

        # ATTACK: client talks to attacker's public key
        #         instead of the real server's public key
        log("  [Attacker] Substituting server public key with "
            "attacker's key ...")
        M1 = c.auth_step1(att.public_key)  # <-- uses WRONG key

        # Server processes M1 using ECDH with client's REGISTERED pub key
        # Since shared secrets differ, r1 extraction will be inconsistent
        M2 = s.auth_step2(M1)
        if M2 is None:
            log("  [Result]  BLOCKED at Step 2 (r1 mismatch -> "
                "MITM detected) \u2713")
            return True

        # If somehow Step 2 passed (shouldn't happen), continue
        M3 = c.auth_step3(M2)
        if M3 is None:
            log("  [Result]  BLOCKED at Step 3 (C4 != C8) \u2713")
            return True

        M4 = s.auth_step4(M3)
        if M4 is None:
            log("  [Result]  BLOCKED at Step 4 (C5 mismatch) \u2713")
            return True

        ok = not c.auth_finalize(M4)
        log(f"  [Result]  {'BLOCKED (final check) \u2713' if ok else 'NOT blocked \u2717'}")
        return ok

    @staticmethod
    def impersonation_attack() -> bool:
        """Attacker registers with wrong pre-shared key."""
        log("\n  [ATTACK] -- Impersonation Attack --")
        real_K = CryptoUtils.rand_bytes()
        s = MedicalServer("srv")
        fake = IoTClient("impostor")
        fake_K = CryptoUtils.rand_bytes()  # wrong key
        log("  [Attacker] Registering with wrong pre-shared key ...")
        resp = s.register(fake.create_registration_msg(fake_K), real_K)
        ok = resp.get("status") == "failed"
        log(f"  [Result]  {'BLOCKED \u2713' if ok else 'NOT blocked \u2717'}")
        return ok

    @staticmethod
    def data_tampering() -> bool:
        """Flip bits in ciphertext; AES-GCM tag check must fail."""
        log("\n  [ATTACK] -- Data Tampering --")
        key = CryptoUtils.rand_bytes()
        ciph = AES256GCM(key)
        ct, iv, tag = ciph.encrypt("Heart rate 75 bpm, SpO2 98%")

        # Attacker flips a bit in the ciphertext
        bad = bytearray(ct)
        bad[0] ^= 0xFF
        log("  [Attacker] Flipped bits in ciphertext ...")

        try:
            ciph.decrypt(bytes(bad), iv, tag)
            log("  [Result]  NOT detected \u2717")
            return False
        except Exception:
            log("  [Result]  DETECTED - GCM tag invalid \u2713")
            return True

    @classmethod
    def run_all(cls) -> Dict[str, bool]:
        log("\n" + "=" * 70)
        log("   SECURITY ATTACK SIMULATIONS")
        log("=" * 70)
        r = dict(
            replay        = cls.replay_attack(),
            mitm          = cls.mitm_attack(),
            impersonation = cls.impersonation_attack(),
            tampering     = cls.data_tampering(),
        )
        log("\n  -- Summary --")
        for name, blocked in r.items():
            sym = "\u2713" if blocked else "\u2717"
            stat = "BLOCKED" if blocked else "FAILED"
            log(f"    {name:25s}  {stat} {sym}")
        return r


# ======================================================================
#                  PERFORMANCE BENCHMARKING
# ======================================================================
class Benchmark:
    """ECC-256 + AES-256  vs  RSA-3072 comparative benchmarks."""

    def __init__(self, n: int = Config.BENCH_ITERATIONS):
        self.n = n
        self.R: Dict[str, Any] = {}

    @staticmethod
    def _sample_json() -> str:
        return json.dumps(dict(
            patient="P001", hr=75, bp="120/80", temp=36.8, spo2=98))

    # ── Key Generation ────────────────────────────────────────────────
    def keygen(self) -> Dict:
        log("\n  Benchmarking key generation ...")
        ecc_t = []
        for _ in range(self.n):
            kp = ECCKeyPair()
            ecc_t.append(kp.generate())

        rsa_t = []
        rsa_n = min(self.n, Config.BENCH_RSA_ITERS)
        for _ in range(rsa_n):
            kp = RSAKeyPair()
            rsa_t.append(kp.generate())

        self.R["keygen"] = dict(ecc=ecc_t, rsa=rsa_t)
        log(f"    ECC-256  : {np.mean(ecc_t)*1e3:.2f} ms  "
            f"(+/-{np.std(ecc_t)*1e3:.2f})")
        log(f"    RSA-3072 : {np.mean(rsa_t)*1e3:.2f} ms  "
            f"(+/-{np.std(rsa_t)*1e3:.2f})")
        ratio = np.mean(rsa_t) / np.mean(ecc_t) if np.mean(ecc_t) > 0 else 0
        log(f"    Speed-up : {ratio:.1f}x")
        return self.R["keygen"]

    # ── Encryption ────────────────────────────────────────────────────
    def encryption(self) -> Dict:
        log("\n  Benchmarking encryption ...")
        data = self._sample_json()

        # ECC + AES-256
        k1 = ECCKeyPair(); k1.generate()
        k2 = ECCKeyPair(); k2.generate()
        shared = k1.ecdh(k2.public_key)
        aes = AES256GCM(CryptoUtils.derive_aes_key(shared))
        ecc_t = []
        for _ in range(self.n):
            t0 = time.perf_counter()
            aes.encrypt(data)
            ecc_t.append(time.perf_counter() - t0)

        # RSA (encrypts small chunks directly)
        rk = RSAKeyPair(); rk.generate()
        chunk = data[:190].encode()
        rsa_t = []
        for _ in range(self.n):
            t0 = time.perf_counter()
            rk.encrypt(chunk)
            rsa_t.append(time.perf_counter() - t0)

        self.R["enc"] = dict(ecc=ecc_t, rsa=rsa_t)
        log(f"    ECC+AES  : {np.mean(ecc_t)*1e3:.4f} ms")
        log(f"    RSA-3072 : {np.mean(rsa_t)*1e3:.4f} ms")
        return self.R["enc"]

    # ── Decryption ────────────────────────────────────────────────────
    def decryption(self) -> Dict:
        log("\n  Benchmarking decryption ...")
        data = self._sample_json()

        k1 = ECCKeyPair(); k1.generate()
        k2 = ECCKeyPair(); k2.generate()
        shared = k1.ecdh(k2.public_key)
        aes = AES256GCM(CryptoUtils.derive_aes_key(shared))
        ct, iv, tag = aes.encrypt(data)
        ecc_t = []
        for _ in range(self.n):
            t0 = time.perf_counter()
            aes.decrypt(ct, iv, tag)
            ecc_t.append(time.perf_counter() - t0)

        rk = RSAKeyPair(); rk.generate()
        ct_rsa = rk.encrypt(data[:190].encode())
        rsa_t = []
        for _ in range(self.n):
            t0 = time.perf_counter()
            rk.decrypt(ct_rsa)
            rsa_t.append(time.perf_counter() - t0)

        self.R["dec"] = dict(ecc=ecc_t, rsa=rsa_t)
        log(f"    ECC+AES  : {np.mean(ecc_t)*1e3:.4f} ms")
        log(f"    RSA-3072 : {np.mean(rsa_t)*1e3:.4f} ms")
        return self.R["dec"]

    # ── Authentication Latency ────────────────────────────────────────
    def auth_latency(self) -> Dict:
        global _quiet
        log("\n  Benchmarking 4-step auth latency ...")
        _quiet = True
        K = CryptoUtils.rand_bytes()
        lats = []
        runs = min(self.n, 50)
        for i in range(runs):
            c = IoTClient(f"b_c{i}")
            s = MedicalServer(f"b_s{i}")
            resp = s.register(c.create_registration_msg(K), K)
            c.handle_reg_response(resp)

            t0 = time.perf_counter()
            run_full_auth(c, s, verbose=False)
            lats.append(time.perf_counter() - t0)
        _quiet = False

        self.R["auth"] = dict(lats=lats)
        log(f"    Mean  : {np.mean(lats)*1e3:.2f} ms  "
            f"(+/-{np.std(lats)*1e3:.2f})")
        log(f"    Min   : {np.min(lats)*1e3:.2f} ms   "
            f"Max : {np.max(lats)*1e3:.2f} ms")
        return self.R["auth"]

    # ── Key Sizes ─────────────────────────────────────────────────────
    def key_sizes(self) -> Dict:
        log("\n  Comparing key sizes ...")
        ek = ECCKeyPair(); ek.generate()
        rk = RSAKeyPair(); rk.generate()
        ks = dict(
            ecc_bits  = ek.bits,
            rsa_bits  = rk.bits,
            ecc_pub_B = len(ek.pub_bytes()),
            ecc_prv_B = len(ek.priv_bytes()),
            rsa_pub_B = len(rk.pub_bytes()),
            rsa_prv_B = len(rk.priv_bytes()),
        )
        self.R["sizes"] = ks
        log(f"    ECC-256   key: {ks['ecc_bits']} bits  |  "
            f"pub {ks['ecc_pub_B']}B  priv {ks['ecc_prv_B']}B")
        log(f"    RSA-3072  key: {ks['rsa_bits']} bits  |  "
            f"pub {ks['rsa_pub_B']}B  priv {ks['rsa_prv_B']}B")
        log(f"    Ratio (RSA/ECC key): "
            f"{ks['rsa_bits']/ks['ecc_bits']:.1f}x")
        return ks

    # ── Run All ───────────────────────────────────────────────────────
    def run_all(self) -> Dict:
        log("\n" + "=" * 70)
        log("   PERFORMANCE BENCHMARKING  -  ECC-256 vs RSA-3072")
        log("=" * 70)
        self.keygen()
        self.encryption()
        self.decryption()
        self.auth_latency()
        self.key_sizes()
        return self.R


# ======================================================================
#                       VISUALISER
# ======================================================================
class Visualiser:
    """Matplotlib charts for the evaluation section."""

    @staticmethod
    def plot_all(R: Dict, attacks: Dict):
        if not HAS_MATPLOTLIB:
            log("  [charts] matplotlib not available - skipping plots")
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(
            "ECC-Based Lightweight Authentication  -  "
            "Performance & Security Evaluation",
            fontsize=15, fontweight="bold")

        blue   = "#2196F3"
        red    = "#FF5722"
        green  = "#4CAF50"
        amber  = "#FFC107"

        # ── 1  Key Generation Time ───────────────────────────────────
        ax = axes[0, 0]
        means = [np.mean(R["keygen"]["ecc"]) * 1e3,
                 np.mean(R["keygen"]["rsa"]) * 1e3]
        stds  = [np.std(R["keygen"]["ecc"]) * 1e3,
                 np.std(R["keygen"]["rsa"]) * 1e3]
        bars = ax.bar(["ECC-256", "RSA-3072"], means, yerr=stds,
                       color=[blue, red], capsize=5,
                       edgecolor="k", alpha=0.85)
        for b, v, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + s + max(means) * 0.02,
                    f"{v:.2f} ms", ha="center",
                    fontweight="bold", fontsize=9)
        ax.set_title("Key Generation Time", fontweight="bold")
        ax.set_ylabel("Time (ms)")
        ax.grid(axis="y", alpha=0.3)

        # ── 2  Encryption Time ───────────────────────────────────────
        ax = axes[0, 1]
        m = [np.mean(R["enc"]["ecc"]) * 1e3,
             np.mean(R["enc"]["rsa"]) * 1e3]
        bars = ax.bar(["ECC+AES-256", "RSA-3072"], m,
                       color=[blue, red], edgecolor="k", alpha=0.85)
        for b, v in zip(bars, m):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() * 1.05,
                    f"{v:.4f} ms", ha="center",
                    fontweight="bold", fontsize=9)
        ax.set_title("Encryption Time", fontweight="bold")
        ax.set_ylabel("Time (ms)")
        ax.grid(axis="y", alpha=0.3)

        # ── 3  Decryption Time ───────────────────────────────────────
        ax = axes[0, 2]
        m = [np.mean(R["dec"]["ecc"]) * 1e3,
             np.mean(R["dec"]["rsa"]) * 1e3]
        bars = ax.bar(["ECC+AES-256", "RSA-3072"], m,
                       color=[blue, red], edgecolor="k", alpha=0.85)
        for b, v in zip(bars, m):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() * 1.05,
                    f"{v:.4f} ms", ha="center",
                    fontweight="bold", fontsize=9)
        ax.set_title("Decryption Time", fontweight="bold")
        ax.set_ylabel("Time (ms)")
        ax.grid(axis="y", alpha=0.3)

        # ── 4  Key Size Comparison ───────────────────────────────────
        ax = axes[1, 0]
        x = np.arange(2)
        w = 0.35
        ks = R["sizes"]
        pub = [ks["ecc_pub_B"] * 8, ks["rsa_pub_B"] * 8]
        prv = [ks["ecc_prv_B"] * 8, ks["rsa_prv_B"] * 8]
        ax.bar(x - w / 2, pub, w, label="Public key",
               color=green, edgecolor="k", alpha=0.85)
        ax.bar(x + w / 2, prv, w, label="Private key",
               color=amber, edgecolor="k", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(["ECC-256", "RSA-3072"])
        ax.set_title("Key Size (bits)", fontweight="bold")
        ax.set_ylabel("Bits")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        # ── 5  Auth Latency Distribution ─────────────────────────────
        ax = axes[1, 1]
        lats = np.array(R["auth"]["lats"]) * 1e3
        ax.hist(lats, bins=15, color=blue, edgecolor="k", alpha=0.75)
        ax.axvline(np.mean(lats), color="red", ls="--",
                   label=f"mean {np.mean(lats):.2f} ms")
        ax.set_title("4-Step Auth Latency Distribution",
                      fontweight="bold")
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(alpha=0.3)

        # ── 6  Attack Resistance ─────────────────────────────────────
        ax = axes[1, 2]
        names = list(attacks.keys())
        vals  = [int(v) for v in attacks.values()]
        cols  = [green if v else red for v in vals]
        bars  = ax.bar(names, vals, color=cols, edgecolor="k", alpha=0.85)
        for b in bars:
            lbl = "\u2713" if b.get_height() else "\u2717"
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.03,
                    lbl, ha="center", fontsize=14,
                    color="green" if b.get_height() else "red")
        ax.set_ylim(0, 1.35)
        ax.set_title("Attack Resistance", fontweight="bold")
        ax.set_ylabel("Blocked (1 = yes)")
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fname = "ecc_iot_health_results.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        log(f"\n  Chart saved -> {fname}")
        try:
            plt.show()
        except Exception:
            pass


# ======================================================================
#                 MAIN  -  FULL SYSTEM SIMULATION
# ======================================================================
def main():
    banner = r"""
 =====================================================================
 |  ECC-Based Lightweight Authentication Scheme                      |
 |  for IoT Networks in Health Information Systems                   |
 |=================================================================== |
 |  Curve  : NIST P-256   (y^2 = x^3 + ax + b)                     |
 |  KDF    : HKDF-SHA256                                             |
 |  Cipher : AES-256-GCM                                            |
 |  Auth   : 4-step ECDH mutual handshake                           |
 =====================================================================
    """
    print(banner)

    pre_K = CryptoUtils.rand_bytes()   # pre-shared provisioning secret

    # ──────────────────────── SETUP ───────────────────────────────────
    print("=" * 70)
    print("  SYSTEM INITIALISATION")
    print("=" * 70)

    print("\n  -- Layer 3: Medical Server --")
    server = MedicalServer("MS-HOSPITAL-01")

    print("\n  -- Layer 2: Gateway --")
    gateway = Gateway("GW-WARD-A")
    log(f"  [Gateway {gateway.id}] online")

    print("\n  -- Layer 1: IoT Client (Patient Device) --")
    client = IoTClient("PATIENT-001")

    # ──────────────────── PHASE 1: REGISTRATION ──────────────────────
    print("\n" + "=" * 70)
    print("  PHASE 1 - CLIENT REGISTRATION")
    print("=" * 70)

    M1r = client.create_registration_msg(pre_K)
    M1r = gateway.relay(M1r, client.id, server.id)
    rsp = server.register(M1r, pre_K)
    rsp = gateway.relay(rsp, server.id, client.id)
    client.handle_reg_response(rsp)

    # ────────────── PHASE 2: 4-STEP AUTHENTICATION ───────────────────
    print("\n" + "=" * 70)
    print("  PHASE 2 - 4-STEP MUTUAL AUTHENTICATION  (ECDH)")
    print("=" * 70)

    srv_pub = server.keys.public_key

    print("\n  -- Step 1: Client -> Server --")
    t_auth_start = time.perf_counter()
    M1 = client.auth_step1(srv_pub)
    M1 = gateway.relay(M1, client.id, server.id)

    print("\n  -- Step 2: Server -> Client --")
    M2 = server.auth_step2(M1)
    assert M2 is not None, "Auth failed at step 2"
    M2 = gateway.relay(M2, server.id, client.id)

    print("\n  -- Step 3: Client -> Server --")
    M3 = client.auth_step3(M2)
    assert M3 is not None, "Auth failed at step 3 (C4 != C8)"
    M3 = gateway.relay(M3, client.id, server.id)

    print("\n  -- Step 4: Server -> Client  (final) --")
    M4 = server.auth_step4(M3)
    assert M4 is not None, "Auth failed at step 4"
    M4 = gateway.relay(M4, server.id, client.id)

    ok = client.auth_finalize(M4)
    t_auth = time.perf_counter() - t_auth_start
    assert ok, "Mutual authentication failed!"

    print(f"\n  [OK] Mutual authentication COMPLETE   "
          f"({t_auth * 1e3:.2f} ms)")
    print(f"  [OK] Session key established via ECDH")
    print(f"  [OK] No private key transmitted over the channel")

    # ──────────────── SECURE DATA TRANSMISSION ───────────────────────
    print("\n" + "=" * 70)
    print("  SECURE DATA TRANSMISSION  (AES-256-GCM)")
    print("=" * 70)

    for i in range(1, 4):
        print(f"\n  -- Sensor Reading #{i} --")
        reading = client.sensor_reading()
        log(f"  [Sensor] HR={reading['heart_rate']} bpm  "
            f"BP={reading['bp_systolic']}/{reading['bp_diastolic']}  "
            f"Temp={reading['body_temp']}C  "
            f"SpO2={reading['spo2']}%")

        t0 = time.perf_counter()
        enc = client.encrypt_data(reading)
        t_enc = time.perf_counter() - t0
        log(f"  [Client] Encrypted in {t_enc * 1e3:.4f} ms  "
            f"({len(enc['ciphertext'])} bytes)")

        enc = gateway.relay(enc, client.id, server.id)
        server.store_record(enc)

        t0 = time.perf_counter()
        dec = server.read_record(client.id)
        t_dec = time.perf_counter() - t0
        log(f"  [Server] Decrypted in {t_dec * 1e3:.4f} ms")

        match = dec == reading
        log(f"  [Verify] sent == received : "
            f"{'PASS \u2713' if match else 'FAIL \u2717'}")

    # ──────────────── GATEWAY STATS ──────────────────────────────────
    print("\n  -- Gateway Statistics --")
    gs = gateway.stats
    log(f"  Messages relayed: {gs['total']}")

    # ──────────────── ATTACKS ────────────────────────────────────────
    atk = AttackSimulator.run_all()

    # ──────────────── BENCHMARKS ─────────────────────────────────────
    bench = Benchmark(n=50)
    R = bench.run_all()

    # ──────────────── SUMMARY TABLE ──────────────────────────────────
    kg_ecc = np.mean(R["keygen"]["ecc"]) * 1e3
    kg_rsa = np.mean(R["keygen"]["rsa"]) * 1e3
    en_ecc = np.mean(R["enc"]["ecc"]) * 1e3
    en_rsa = np.mean(R["enc"]["rsa"]) * 1e3
    de_ecc = np.mean(R["dec"]["ecc"]) * 1e3
    de_rsa = np.mean(R["dec"]["rsa"]) * 1e3
    al     = np.mean(R["auth"]["lats"]) * 1e3

    replay_s = "BLOCKED" if atk["replay"] else "FAILED"
    mitm_s   = "BLOCKED" if atk["mitm"] else "FAILED"
    imp_s    = "BLOCKED" if atk["impersonation"] else "FAILED"
    tamp_s   = "BLOCKED" if atk["tampering"] else "FAILED"

    print("\n" + "=" * 70)
    print("   EVALUATION METRICS SUMMARY")
    print("=" * 70)
    print(f"""
 +----------------------------+------------------+------------------+
 | Metric                     |  ECC-256 + AES   |  RSA-3072        |
 +----------------------------+------------------+------------------+
 | Key Generation Time        |  {kg_ecc:>8.2f} ms    |  {kg_rsa:>8.2f} ms    |
 | Encryption Time            |  {en_ecc:>8.4f} ms    |  {en_rsa:>8.4f} ms    |
 | Decryption Time            |  {de_ecc:>8.4f} ms    |  {de_rsa:>8.4f} ms    |
 | 4-Step Auth Latency        |  {al:>8.2f} ms    |       N/A        |
 | Key Size (security bits)   |   256  (~128)    |  3072  (~128)    |
 +----------------------------+------------------+------------------+
 | Replay Attack Resistance   |  {replay_s:^36s} |
 | MITM Attack Resistance     |  {mitm_s:^36s} |
 | Impersonation Resistance   |  {imp_s:^36s} |
 | Data Tampering Resistance  |  {tamp_s:^36s} |
 | Verification (C4 == C8)    |  {'PASSED':^36s} |
 +----------------------------+-------------------------------------+
    """)

    # ──────────────── CHARTS ─────────────────────────────────────────
    log("  Generating charts ...")
    Visualiser.plot_all(R, atk)

    print("\n" + "=" * 70)
    print("  SIMULATION COMPLETE")
    print("=" * 70)


# ======================================================================
if __name__ == "__main__":
    main()