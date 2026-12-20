package cloud;

import experiment.Transport.EgressLimiter;
import java.util.concurrent.*;


public final class BandwidthValidation {
    public static void main(String[] args) throws Exception {
        EgressLimiter limiter=new EgressLimiter(20_000_000);
        ExecutorService senders=Executors.newFixedThreadPool(2);
        CountDownLatch ready=new CountDownLatch(2),start=new CountDownLatch(1);
        Callable<Void> send=()->{
            ready.countDown();start.await();
            for(int i=0;i<64;i++) limiter.pace(65536);
            return null;
        };
        Future<Void> first=senders.submit(send),second=senders.submit(send);
        try {
            ready.await();long began=System.nanoTime();start.countDown();
            first.get(5,TimeUnit.SECONDS);second.get(5,TimeUnit.SECONDS);
            double seconds=(System.nanoTime()-began)/1e9;
            double required=2.0*64*65536/20_000_000;
            if(seconds<required-.002) throw new AssertionError("Aggregate byte budget exceeded");
            System.out.printf(java.util.Locale.ROOT,"PASS two_senders_bytes=%d elapsed_seconds=%.6f minimum_seconds=%.6f fixed_latency_ms=0%n",2*64*65536,seconds,required);
        } finally {senders.shutdownNow();}
        for(double rate:new double[]{-1,Double.NaN,Double.POSITIVE_INFINITY}) {
            try{new EgressLimiter(rate);throw new AssertionError("Invalid rate accepted");}
            catch(IllegalArgumentException expected){}
        }
        new EgressLimiter(0).pace(65536);
    }
}
