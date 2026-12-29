//! Cross-platform OS process-tree supervision so cancelling a job or daemon exit/crash
//! guarantees child GPU processes terminate cleanly with zero zombie VRAM leaks.
//!
//! - Unix (`#[cfg(unix)]`): runs child in its own session/process group (`setsid`/`setpgid`)
//!   and signals the entire process group (`-pgid`) with `SIGTERM` -> grace -> `SIGKILL`.
//! - Windows (`#[cfg(windows)]`): creates a Win32 Job Object configured with
//!   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, assigns the child via `AssignProcessToJobObject`,
//!   and terminates the whole process tree via `TerminateJobObject`.

use std::io;
use std::process::ExitStatus;
use std::time::Duration;

use tokio::process::{Child, ChildStderr, ChildStdout, Command};

#[cfg(windows)]
struct WindowsJobObject(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
unsafe impl Send for WindowsJobObject {}
#[cfg(windows)]
unsafe impl Sync for WindowsJobObject {}

#[cfg(windows)]
impl WindowsJobObject {
    fn create_kill_on_close() -> io::Result<Self> {
        use std::mem::{size_of, zeroed};
        use std::ptr;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        let handle = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }

        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

        let ok = unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if ok == 0 {
            let err = io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(err);
        }

        Ok(Self(handle))
    }

    fn assign_process(&self, process_handle: windows_sys::Win32::Foundation::HANDLE) -> io::Result<()> {
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;

        let ok = unsafe { AssignProcessToJobObject(self.0, process_handle) };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn terminate(&self, exit_code: u32) {
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;
        unsafe {
            let _ = TerminateJobObject(self.0, exit_code);
        }
    }
}

#[cfg(windows)]
impl Drop for WindowsJobObject {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        if !self.0.is_null() {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

/// Supervised subprocess owning an isolated OS process group (Unix) or Job Object (Windows).
pub struct SupervisedChild {
    child: Child,
    reaped: bool,
    #[cfg(unix)]
    pgid: i32,
    #[cfg(windows)]
    job: Option<WindowsJobObject>,
}

impl SupervisedChild {
    /// Spawn `cmd` under OS process-tree supervision.
    pub fn spawn(cmd: &mut Command) -> io::Result<Self> {
        #[cfg(unix)]
        {
            // Place child in its own session and process group so `-pgid` signals the entire tree.
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setsid() == -1 && libc::setpgid(0, 0) == -1 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
            let child = cmd.spawn()?;
            let pgid = child.id().unwrap_or(0) as i32;
            Ok(Self {
                child,
                reaped: false,
                pgid,
            })
        }

        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::CREATE_NEW_PROCESS_GROUP;

            let job = WindowsJobObject::create_kill_on_close()?;
            cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
            let mut child = cmd.spawn()?;
            if let Some(raw_handle) = child.raw_handle() {
                if let Err(err) = job.assign_process(raw_handle) {
                    let _ = child.start_kill();
                    return Err(err);
                }
            }
            Ok(Self {
                child,
                reaped: false,
                job: Some(job),
            })
        }

        #[cfg(not(any(unix, windows)))]
        {
            let child = cmd.spawn()?;
            Ok(Self {
                child,
                reaped: false,
            })
        }
    }

    pub fn id(&self) -> Option<u32> {
        self.child.id()
    }

    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.stdout.take()
    }

    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.stderr.take()
    }

    pub async fn wait(&mut self) -> io::Result<ExitStatus> {
        let status = self.child.wait().await?;
        self.reaped = true;
        Ok(status)
    }

    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        let res = self.child.try_wait()?;
        if res.is_some() {
            self.reaped = true;
        }
        Ok(res)
    }

    /// Gracefully terminate the entire process tree (`SIGTERM` -> grace -> `SIGKILL` on Unix;
    /// `TerminateJobObject` on Windows) and reap the child process.
    pub async fn terminate_gracefully(&mut self, grace: Duration) {
        if self.reaped {
            return;
        }

        #[cfg(unix)]
        {
            if self.pgid > 0 {
                unsafe {
                    libc::kill(-self.pgid, libc::SIGTERM);
                }
            }
            if tokio::time::timeout(grace, self.child.wait()).await.is_ok() {
                self.reaped = true;
                // Ensure any lingering grandchildren in the process group are also terminated.
                if self.pgid > 0 {
                    unsafe {
                        libc::kill(-self.pgid, libc::SIGKILL);
                    }
                }
                return;
            }
            if self.pgid > 0 {
                unsafe {
                    libc::kill(-self.pgid, libc::SIGKILL);
                }
            }
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
            self.reaped = true;
        }

        #[cfg(windows)]
        {
            let _ = grace;
            if let Some(ref job) = self.job {
                job.terminate(1);
            }
            let _ = self.child.kill().await;
            let _ = tokio::time::timeout(Duration::from_secs(3), self.child.wait()).await;
            self.reaped = true;
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = grace;
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
            self.reaped = true;
        }
    }
}

impl Drop for SupervisedChild {
    fn drop(&mut self) {
        if self.reaped {
            return;
        }

        #[cfg(unix)]
        {
            if self.pgid > 0 {
                unsafe {
                    libc::kill(-self.pgid, libc::SIGKILL);
                }
            }
            let _ = self.child.start_kill();
        }

        #[cfg(windows)]
        {
            if let Some(ref job) = self.job {
                job.terminate(1);
            }
            let _ = self.child.start_kill();
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = self.child.start_kill();
        }
    }
}
