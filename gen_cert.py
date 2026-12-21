"""
Generates a self-signed SSL cert for local HTTPS.
Run once: python gen_cert.py
Requires: pip install cryptography
"""
import ipaddress
import datetime
import pathlib
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import socket

HERE = pathlib.Path(__file__).resolve().parent

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

local_ip = get_local_ip()
print(f"Detected local IP: {local_ip}")

def existing_certificate_matches(ip):
    cert_path = HERE / "cert.pem"
    key_path = HERE / "key.pem"
    try:
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        now = datetime.datetime.now(datetime.timezone.utc)
        sans = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        cert_public_key = cert.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        key_public_key = key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return (
            ipaddress.IPv4Address(ip) in sans.get_values_for_type(x509.IPAddress)
            and cert.not_valid_before_utc <= now <= cert.not_valid_after_utc
            and cert_public_key == key_public_key
        )
    except (OSError, ValueError, TypeError, x509.ExtensionNotFound):
        return False

if existing_certificate_matches(local_ip):
    print("Existing certificate is valid for this IP; keeping it.")
    raise SystemExit(0)

print("Generating a new certificate for the current LAN IP...")

# Generate private key
key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

# Build cert
subject = issuer = x509.Name([
    x509.NameAttribute(NameOID.COMMON_NAME, local_ip),
])
cert = (
    x509.CertificateBuilder()
    .subject_name(subject)
    .issuer_name(issuer)
    .public_key(key.public_key())
    .serial_number(x509.random_serial_number())
    .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
    .not_valid_after(
        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365)
    )
    .add_extension(
        x509.SubjectAlternativeName([
            x509.IPAddress(ipaddress.IPv4Address(local_ip)),
            x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
        ]),
        critical=False,
    )
    .sign(key, hashes.SHA256())
)

(HERE / "key.pem").write_bytes(
    key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
)
(HERE / "cert.pem").write_bytes(
    cert.public_bytes(serialization.Encoding.PEM)
)

print("\nCert generated successfully.")
print("\nNow run:  run_https.bat")
print(f"On mobile Chrome open:  https://{local_ip}:8501")
print("(tap Advanced → Proceed when Chrome warns about the cert)")
