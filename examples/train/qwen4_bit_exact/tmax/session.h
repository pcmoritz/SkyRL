/* Trusted PID 1 inside a fresh unshare -Urnifp namespace.
 * No mount, host socket, credential, or control descriptor reaches a task.
 * All requests are sent by the parent Box. A child cannot frame a reply.
 */
#include <errno.h>
#include <fcntl.h>
#include <net/if.h>
#include <netinet/in.h>
#include <stdint.h>
#include <signal.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>

static void loopback_only(void) {
    // Refuse any preconfigured namespace or non-loopback interface.
    struct if_nameindex *all = if_nameindex();
    if (!all || !all[0].if_index || all[1].if_index || strcmp(all[0].if_name, "lo"))
        exit(125);
    if_freenameindex(all);
    int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    CHECK(fd);
    struct ifreq req = {.ifr_name = "lo"};
    CHECK(ioctl(fd, SIOCGIFFLAGS, &req));
    if (!(req.ifr_flags & IFF_LOOPBACK) || req.ifr_flags & IFF_UP)
        exit(125);
    req.ifr_flags |= IFF_UP;
    CHECK(ioctl(fd, SIOCSIFFLAGS, &req));
    close(fd);
}

static void transfer(int fd, void *buf, size_t len, int send_data) {
    char *p = buf;
    while (len) {
        ssize_t n = send_data ? write(fd, p, len) : read(fd, p, len);
        if (n < 0 && errno == EINTR) continue;
        if (!n) _exit(0);
        if (n < 0) _exit(125);
        len -= n;
        p += n;
    }
}

static char *read_arg(size_t length) {
    if (length > 131071) _exit(125);
    char *s = calloc(length + 1, 1);
    if (!s) _exit(125);
    transfer(0, s, length, 0);
    if (memchr(s, '\0', length)) _exit(125);
    return s;
}

static int64_t now_ms(void) {
    struct timespec t;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &t));
    return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void reap(void) {
    while (waitpid(-1, NULL, WNOHANG) > 0) {}
}

static int session_loop(void) {
    // Restrict dumpability even if the guest image supplies its own proc paths.
    CHECK(prctl(PR_SET_DUMPABLE, 0));
    for (;;) {
        uint32_t req[5]; // command bytes, arg bytes, has_arg, stdin bytes, deadline ms
        transfer(0, req, sizeof(req), 0);
        if (req[2] > 1 || req[3] > 64*1024*1024 || req[4] > 600000) return 125;
        char *cmd = read_arg(req[0]);
        char *arg = read_arg(req[1]);
        int in = memfd_create("input", MFD_CLOEXEC);
        int out = memfd_create("output", MFD_CLOEXEC);
        CHECK(in); CHECK(out);
        char buf[16384];
        for (size_t left = req[3]; left;) {
            size_t size = left < sizeof(buf) ? left : sizeof(buf);
            transfer(0, buf, size, 0);
            transfer(in, buf, size, 1);
            left -= size;
        }
        CHECK(lseek(in, 0, SEEK_SET));
        reap();
        int64_t end = now_ms() + req[4];
        pid_t pid = fork();
        CHECK(pid);
        if (pid == 0) {
            CHECK(setsid());
            CHECK(dup2(in, 0)); CHECK(dup2(out, 1)); CHECK(dup2(out, 2));
            CHECK(close_range(3, ~0U, 0));
            execl("/bin/bash", "bash", "-c", cmd, "bash", req[2] ? arg : NULL, (char *)NULL);
            _exit(126);
        }
        close(in);
        free(cmd); free(arg);
        int status = 0, timed_out = 0;
        for (;;) {
            pid_t done = waitpid(-1, &status, WNOHANG);
            if (done == pid) break;
            if (done < 0 && errno != EINTR) return 125;
            if (now_ms() >= end) {
                timed_out = 1;
                kill(-pid, SIGKILL);
                kill(pid, SIGKILL);
                CHECK(waitpid(pid, &status, 0));
                break;
            }
            if (!done) usleep(5000);
        }
        // Use pread, never share a seek offset with a running service.
        off_t size = lseek(out, 0, SEEK_END);
        CHECK(size);
        int n = pread(out, buf, size > 10000 ? 5000 : (size_t)size, 0);
        CHECK(n);
        if (size > 10000) {
            const char msg[] = "\n[Output truncated. Limit the output of your command.]\n";
            memcpy(buf + n, msg, sizeof(msg) - 1);
            n += sizeof(msg) - 1;
            int rest = pread(out, buf + n, 5000, size - 5000);
            CHECK(rest);
            n += rest;
        }
        close(out);
        int32_t reply[3] = {WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status), n, timed_out};
        transfer(1, reply, sizeof(reply), 1);
        transfer(1, buf, n, 1);
    }
}

/* Export a listener created in this new network namespace to the trusted
 * parent. The task never inherits the control socket or a host descriptor. */
static void export_listener(int control) {
    if (control < 3) exit(125);
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    CHECK(fd);
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons(18118),
                               .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    CHECK(bind(fd, (struct sockaddr *)&addr, sizeof(addr)));
    CHECK(listen(fd, 12));
    union { struct cmsghdr align; char buf[CMSG_SPACE(sizeof(int))]; } control_data = {0};
    struct iovec io = {.iov_base = "L", .iov_len = 1};
    struct msghdr msg = {.msg_iov = &io, .msg_iovlen = 1, .msg_control = control_data.buf,
                         .msg_controllen = sizeof(control_data.buf)};
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cmsg), &fd, sizeof(fd));
    CHECK(sendmsg(control, &msg, MSG_NOSIGNAL));
    close(fd);
    close(control);
}

#include <sys/random.h>
#include <sys/stat.h>
/* No host device is mounted in a guest. Provide a per-episode stream
 * of fresh kernel bytes for tools which open /dev/urandom directly. */
static int random_stream(void) {
    int dir = open("/dev", O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    CHECK(dir);
    CHECK(mkfifoat(dir,"urandom",0600));
    int fd = openat(dir, "urandom", O_RDWR|O_CLOEXEC|O_NOFOLLOW);
    CHECK(fd);
    close(dir);
    return fd;
}

static void serve_random(int fd) {
    pid_t pid=fork();
    CHECK(pid);
    if (!pid) {
        CHECK(dup2(fd, 0));
        CHECK(close_range(1,~0U,0));
        for (;;) {
            char block[4096];
            ssize_t n=getrandom(block,sizeof block,0);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) _exit(125);
            transfer(0,block,n,1);
        }
    }
    close(fd);
}
