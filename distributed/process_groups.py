import os
import subprocess


def live_groups():
    result=subprocess.run(['ps','-axo','pgid=,stat='],capture_output=True,text=True,check=True)
    return {int(parts[0]) for line in result.stdout.splitlines()
            if len(parts:=line.split())==2 and not parts[1].startswith('Z')}


def signal_groups(groups,signum):
    for group in set(groups)&live_groups():
        if group<=1 or group==os.getpgrp():
            raise ValueError('refusing to signal coordinator/system process group')
        try:
            os.killpg(group,signum)
        except ProcessLookupError:
            pass
        except PermissionError:


            listing=subprocess.run(['ps','-axo','pid=,pgid=,uid=,stat='],capture_output=True,text=True,check=True)
            members=[]
            for line in listing.stdout.splitlines():
                parts=line.split()
                if len(parts)==4 and int(parts[1])==group and not parts[3].startswith('Z'):
                    if int(parts[2])!=os.getuid():raise PermissionError('process group contains a different user')
                    members.append(int(parts[0]))
            for pid in members:
                try:os.kill(pid,signum)
                except ProcessLookupError:pass
