// Check the server's health endpoint without loading a model or using an external HTTP client.
use std::io::{BufRead, BufReader, Write};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::time::Duration;

fn address(bind: &str, port: &str) -> Result<SocketAddr, String> {
    let bind = match bind { "0.0.0.0" | "localhost" => "127.0.0.1", "::" => "::1", _ => bind };
    let ip = bind.parse::<IpAddr>().map_err(|_| format!("--bind {bind}: this is not an IP address"))?;
    let port = port.split(',').next().unwrap_or("8083").trim().parse::<u16>().map_err(|_| format!("--port: '{port}' is not a port"))?;
    Ok(SocketAddr::new(ip, port))
}

fn status_code(line: &str) -> Option<u16> {
    if !line.starts_with("HTTP/") { return None; }
    line.split_whitespace().nth(1)?.parse().ok()
}

pub fn run(a: &crate::Args) -> Result<(), String> {
    let address = address(a.str("bind").unwrap_or("127.0.0.1"), a.str("port").unwrap_or("8083"))?;
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(5)).map_err(|e| format!("{address}: {e}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).map_err(|e| format!("{address}: {e}"))?;
    stream.set_write_timeout(Some(Duration::from_secs(5))).map_err(|e| format!("{address}: {e}"))?;
    stream.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n").map_err(|e| format!("{address}: {e}"))?;
    let mut status = String::new();
    BufReader::new(stream).read_line(&mut status).map_err(|e| format!("{address}: {e}"))?;
    let code = status_code(&status).ok_or_else(|| format!("{address}: invalid HTTP status line"))?;
    if code == 200 { Ok(()) } else { Err(format!("{address}: /health returned {code}")) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    #[test]
    fn address_uses_loopback_and_the_first_port() {
        assert_eq!(address("0.0.0.0", "8083,8082").unwrap(), SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8083));
        assert_eq!(address("::", "8083").unwrap(), SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8083));
        assert_eq!(address("127.0.0.1", "8082").unwrap(), SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8082));
        assert!(address("127.0.0.1", "nope").is_err());
    }

    #[test]
    fn status_is_read_from_the_first_line() {
        assert_eq!(status_code("HTTP/1.0 200 OK\r\n"), Some(200));
        assert_eq!(status_code("HTTP/1.1 503 Service Unavailable\r\n"), Some(503));
        assert_eq!(status_code("not HTTP"), None);
        assert_eq!(status_code("garbage 200"), None);
    }
}
