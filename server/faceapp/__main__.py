"""Start the server and show the pairing code: python -m faceapp [--lan]"""
import argparse
import datetime
import hashlib
import ipaddress
import socket
import ssl
from urllib.parse import urlencode

import segno
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from .config import settings


def local_address() -> str:
    """The address other devices reach this computer on. Sends no packets."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def certificate():
    """A self-signed certificate. The app trusts exactly this one, by fingerprint."""
    folder = settings.data_dir / "tls"
    cert_path, key_path = folder / "cert.pem", folder / "key.pem"
    if not cert_path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "FaceApp")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
                .not_valid_after(now + datetime.timedelta(days=3650))
                .add_extension(x509.SubjectAlternativeName([x509.DNSName("faceapp.local")]), False)
                .sign(key, hashes.SHA256()))
        key_path.touch(mode=0o600)
        key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    der = ssl.PEM_cert_to_DER_cert(cert_path.read_text())
    return cert_path, key_path, hashlib.sha256(der).hexdigest()


def main():
    parser = argparse.ArgumentParser(prog="faceapp")
    parser.add_argument("--lan", action="store_true", help="accept connections from other devices")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--address", help="address the phone should use, for example a laptop that forwards the port")
    args = parser.parse_args()

    cert, key, fingerprint = certificate()
    address = args.address or (local_address() if args.lan else "127.0.0.1")
    link = "faceapp://pair?" + urlencode({"url": f"https://{address}:{args.port}", "token": settings.token,
                                          "fp": fingerprint})
    print(f"\nFaceApp server on https://{address}:{args.port}")
    if args.lan:
        if ipaddress.ip_address(local_address()).is_global:
            print("\nNOTE: this computer has a public internet address, so the port may be reachable from anywhere.\n"
                  "Traffic is encrypted and needs the token below, but allow only your own network in the firewall\n"
                  "if you can, for example: sudo ufw allow from <your network> to any port", args.port)
    if args.lan or args.address:
        print("\nScan this in the app, or paste the link. Treat it like a password.\n")
        segno.make(link).terminal(compact=True)
    else:
        print("Only this computer can connect. Add --lan to use it from a phone.")
    print(f"\n{link}\n", flush=True)
    uvicorn.run("faceapp.app:app", host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port,
                ssl_certfile=str(cert), ssl_keyfile=str(key), log_level="warning")


if __name__ == "__main__":
    main()
