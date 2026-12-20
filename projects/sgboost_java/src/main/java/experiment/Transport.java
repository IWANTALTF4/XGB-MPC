package experiment;

import java.io.IOException;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.OutputStream;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.net.Socket;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.LockSupport;


public final class Transport {
    private Transport() {}
    public static final AtomicLong sent = new AtomicLong(), received = new AtomicLong();
    private static final EgressLimiter EGRESS = new EgressLimiter(
        Args.real("bandwidth-mbps", 20) * 1_000_000.0);
    private static final long MESSAGE_DELAY_NANOS = messageDelayNanos();

    private static long messageDelayNanos() {
        double milliseconds=Args.real("latency-ms", 0);
        if(!Double.isFinite(milliseconds) || milliseconds<0 || milliseconds>Long.MAX_VALUE/1_000_000.0)
            throw new IllegalArgumentException("Invalid latency");
        return (long)Math.ceil(milliseconds*1_000_000.0);
    }


    public static final class EgressLimiter {
        private final double bytesPerSecond;
        private long next=System.nanoTime();
        public EgressLimiter(double rate) {
            if(!Double.isFinite(rate) || rate<0) throw new IllegalArgumentException("Invalid bandwidth");
            bytesPerSecond=rate;
        }
        private synchronized long reserve(int count) {
            next=Math.max(next,System.nanoTime())+(long)Math.ceil(count*1_000_000_000.0/bytesPerSecond);
            return next;
        }
        public void pace(int count) throws InterruptedIOException {
            if(bytesPerSecond==0 || count==0) return;
            long due=reserve(count), remaining;
            while((remaining=due-System.nanoTime())>0) {
                LockSupport.parkNanos(remaining);
                if(Thread.currentThread().isInterrupted()) throw new InterruptedIOException("Bandwidth wait interrupted");
            }
        }
    }

    private static OutputStream pacedOutput(Socket socket) throws IOException {
        OutputStream raw=socket.getOutputStream();
        return new OutputStream() {
            private boolean firstWrite=true;
            private void beginMessage() throws InterruptedIOException {
                if(!firstWrite) return;
                firstWrite=false;


                if(MESSAGE_DELAY_NANOS==0) return;
                long due=System.nanoTime()+MESSAGE_DELAY_NANOS,remaining;
                while((remaining=due-System.nanoTime())>0) {
                    LockSupport.parkNanos(remaining);
                    if(Thread.currentThread().isInterrupted())
                        throw new InterruptedIOException("Message delay interrupted");
                }
            }
            public void write(int value) throws IOException {
                beginMessage();EGRESS.pace(1);raw.write(value);sent.incrementAndGet();
            }
            public void write(byte[] bytes,int offset,int length) throws IOException {
                if(length>0) beginMessage();
                for(int start=0;start<length;start+=65536) {
                    int count=Math.min(65536,length-start);
                    EGRESS.pace(count);raw.write(bytes,offset+start,count);sent.addAndGet(count);
                }
            }
            public void flush() throws IOException {raw.flush();firstWrite=true;}
            public void close() throws IOException {raw.close();}
        };
    }
    public static ObjectInputStream trainingInput(Socket socket) throws IOException {
        return input(socket);
    }
    public static ObjectInputStream input(Socket socket) throws IOException {
        InputStream raw=socket.getInputStream();
        InputStream counted=new InputStream() {
            public int read() throws IOException {
                int value=raw.read();if(value>=0)received.incrementAndGet();return value;
            }
            public int read(byte[] bytes,int offset,int length) throws IOException {
                int count=raw.read(bytes,offset,length);if(count>0)received.addAndGet(count);return count;
            }
            public void close() throws IOException {raw.close();}
        };
        return new ObjectInputStream(new BufferedInputStream(counted,65536));
    }
    public static ObjectOutputStream trainingOutput(Socket socket) throws IOException {
        return output(socket);
    }
    public static ObjectOutputStream output(Socket socket) throws IOException {
        socket.setTcpNoDelay(true);
        ObjectOutputStream stream = new ObjectOutputStream(
            new BufferedOutputStream(pacedOutput(socket), 65536));


        stream.flush();
        return stream;
    }
    public static Socket connect(String host, int port) throws IOException {
        long deadline=System.nanoTime()+30_000_000_000L;
        while(true) {
            try { Socket socket=new Socket(host,port); socket.setTcpNoDelay(true); return socket; }
            catch(java.net.ConnectException error) {
                if(System.nanoTime()>deadline)throw error;
                try {Thread.sleep(20);} catch(InterruptedException interrupted) {
                    Thread.currentThread().interrupt();throw new IOException(interrupted);
                }
            }
        }
    }
}
