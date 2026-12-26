#define _GNU_SOURCE
#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>
#include <linux/capability.h>
#include <sys/syscall.h>
#include <linux/seccomp.h>
#include <linux/filter.h>
#include <linux/audit.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <stddef.h>
#define CHECK(x) do { if ((x)<0) {perror(#x);exit(125);} } while(0)
#define BLOCK(n) BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_##n,0,1), BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM)
#include "session.h"
static void lim(int id,rlim_t v){struct rlimit r={v,v};CHECK(setrlimit(id,&r));}
int main(int argc,char**argv){
 if (argc<4 || getpid()!=1 || getuid()!=0) return 125;
 CHECK(prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0));
 int session = (argc == 4 || argc == 5) && !strcmp(argv[3],"--local-session");
 if (session) {
  loopback_only();
  if (argc == 5) export_listener(atoi(argv[4]));
 }
 CHECK(chdir(argv[1])); CHECK(chroot(".")); CHECK(chdir("/"));
 CHECK(close_range(3,~0U,0));
 for(int i=0;i<=CAP_LAST_CAP;i++) CHECK(prctl(PR_CAPBSET_DROP,i,0,0,0));
 struct __user_cap_header_struct head={_LINUX_CAPABILITY_VERSION_3,0};
 struct __user_cap_data_struct dat[2]={{0}};
 CHECK(syscall(SYS_capset,&head,&dat));
 lim(RLIMIT_CORE,0);lim(RLIMIT_AS,3221225472UL);lim(RLIMIT_FSIZE,256UL*1024*1024);
 lim(RLIMIT_CPU,120); lim(RLIMIT_NOFILE,512);lim(RLIMIT_NPROC,4096);
 int random_fd = session ? random_stream() : -1;
 struct sock_filter f[]={
  BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,arch)),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,AUDIT_ARCH_X86_64,1,0),BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS),
  BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,nr)),
  BPF_JUMP(BPF_JMP|BPF_JGE|BPF_K,0x40000000,0,1),BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_KILL_PROCESS),
  BLOCK(mount),BLOCK(umount2),BLOCK(unshare),BLOCK(setns),BLOCK(chroot),BLOCK(pivot_root),BLOCK(ptrace),BLOCK(bpf),BLOCK(perf_event_open),BLOCK(keyctl),BLOCK(add_key),BLOCK(request_key),BLOCK(io_uring_setup),BLOCK(userfaultfd),BLOCK(open_by_handle_at),BLOCK(name_to_handle_at),BLOCK(mknod),BLOCK(mknodat),BLOCK(process_vm_writev),BLOCK(process_vm_readv),BLOCK(kexec_load),BLOCK(reboot),BLOCK(fsopen),BLOCK(open_tree),BLOCK(move_mount),BLOCK(fsmount),BLOCK(fspick),BLOCK(mount_setattr),BLOCK(pidfd_getfd),
  // Only the opt-in, empty loopback namespace can use local sockets.
  // For all one-command sandboxes the original socket restrictions stand.
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_socket,0,14),
  BPF_STMT(BPF_LD|BPF_IMM,session),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,1,1,0),
  BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM),
  BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,args[0])),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,AF_UNIX,3,0),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,AF_INET,2,0),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,AF_INET6,1,0),
  BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM),
  BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,args[1])),
  BPF_STMT(BPF_ALU|BPF_AND|BPF_K,~(SOCK_CLOEXEC|SOCK_NONBLOCK)),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SOCK_STREAM,2,0),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SOCK_DGRAM,1,0),
  BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM),
  BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ALLOW),
  BPF_STMT(BPF_LD|BPF_IMM,session),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,1,13,0),
  BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,nr)),
  BLOCK(connect),BLOCK(bind),BLOCK(listen),BLOCK(setsockopt),BLOCK(accept),BLOCK(accept4),
  BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,nr)),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_clone3,0,1),BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ERRNO|ENOSYS),
  BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_clone,0,3),
  BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,args[0])),
  BPF_JUMP(BPF_JMP|BPF_JSET|BPF_K,CLONE_NEWUSER|CLONE_NEWNS|CLONE_NEWPID|CLONE_NEWIPC|CLONE_NEWUTS|CLONE_NEWCGROUP|CLONE_NEWNET,0,1),
  BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ERRNO|EPERM),
  BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ALLOW)};
 struct sock_fprog prog={.len=sizeof(f)/sizeof(f[0]),.filter=f};
 CHECK(prctl(PR_SET_SECCOMP,SECCOMP_MODE_FILTER,&prog));
 CHECK(chdir(argv[2]));
 if (session) { serve_random(random_fd); return session_loop(); }
 execv("/bin/bash",argv+3);
 perror("execv"); return 125;
}
