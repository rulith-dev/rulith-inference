//! NSIS runs --prepare-uninstall before checking for the executable. When a
//! desktop owns the engine, only that process can flush its WebView and stop it.
use sha2::{Digest, Sha256};
use std::{
    fs::OpenOptions,
    io::{self, Read, Write},
    os::windows::{
        ffi::OsStrExt,
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::windows::named_pipe::ServerOptions,
};
use windows_sys::Win32::{
    Foundation::WAIT_OBJECT_0,
    Storage::FileSystem::SECURITY_IDENTIFICATION,
    System::{
        Pipes::GetNamedPipeServerProcessId,
        RemoteDesktop::ProcessIdToSessionId,
        Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE},
    },
};

fn address() -> io::Result<String> {
    let exe = std::env::current_exe()?.canonicalize()?;
    let mut session = 0;
    if unsafe { ProcessIdToSessionId(std::process::id(), &mut session) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut hash = Sha256::new();
    for unit in exe.as_os_str().encode_wide() {
        hash.update(unit.to_le_bytes());
    }
    Ok(format!(
        r"\\.\pipe\rulith-inference-setup-{session}-{:x}",
        hash.finalize()
    ))
}

pub fn listen(app: &tauri::AppHandle) -> io::Result<()> {
    let name = address()?;
    let mut pipe = tauri::async_runtime::block_on(async {
        ServerOptions::new()
            .first_pipe_instance(true)
            .max_instances(1)
            .reject_remote_clients(true)
            .create(name)
    })?;
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        while pipe.connect().await.is_ok() {
            if matches!(
                tokio::time::timeout(std::time::Duration::from_secs(5), pipe.read_u8()).await,
                Ok(Ok(1))
            ) {
                let saved = crate::save_for_quit(&app).await;
                let _ = pipe.write_u8(u8::from(saved)).await;
                // Disconnect discards unread pipe data. Let the helper close
                // its end after reading the result before disconnecting ours.
                let _ =
                    tokio::time::timeout(std::time::Duration::from_secs(2), pipe.read_u8()).await;
                if saved {
                    app.exit(0);
                    return;
                }
            }
            if pipe.disconnect().is_err() {
                break;
            }
        }
    });
    Ok(())
}

pub fn prepare() -> Result<(), String> {
    let mut pipe = match OpenOptions::new()
        .read(true)
        .write(true)
        .security_qos_flags(SECURITY_IDENTIFICATION)
        .open(address().map_err(|e| e.to_string())?)
    {
        Ok(pipe) => pipe,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return crate::brain_host::prepare_uninstall()
        }
        Err(e) => return Err(e.to_string()),
    };
    // Hold a process handle before requesting exit, so PID reuse cannot make
    // setup continue early or wait on a different process.
    let process = unsafe {
        let mut pid = 0;
        if GetNamedPipeServerProcessId(pipe.as_raw_handle(), &mut pid) == 0 {
            return Err(io::Error::last_os_error().to_string());
        }
        let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if handle.is_null() {
            return Err(io::Error::last_os_error().to_string());
        }
        OwnedHandle::from_raw_handle(handle)
    };
    let mut saved = [0];
    let response = pipe
        .write_all(&[1])
        .and_then(|()| pipe.read_exact(&mut saved));
    drop(pipe);
    // The updater may have exited between opening its pipe and writing back.
    if response.is_ok() && saved != [1]
        || unsafe { WaitForSingleObject(process.as_raw_handle(), 30_000) } != WAIT_OBJECT_0
    {
        return Err("Desktop did not finish saving and exit".into());
    }
    crate::brain_host::prepare_uninstall()
}
