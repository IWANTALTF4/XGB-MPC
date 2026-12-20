package experiment;

import java.io.*;
import java.lang.management.ManagementFactory;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.locks.LockSupport;


public final class Experiment {
    private Experiment() {}
    private static final String directory=System.getProperty("sgboost.output");
    private static final String role=Args.text("role","unknown");
    private static final double began=clock();
    private static double overheadCPU=0, overheadWall=0, startWall=0;
    private static List<double[]> baseline;
    private static final List<String> points=new ArrayList<>();
    private static double setupSeconds=0, predictionSeconds=0;
    public static boolean enabled(){return directory!=null;}
    public static void begin(){ }
    public static double clock(){return System.nanoTime()/1e9;}
    private static double cpu(){
        return ((com.sun.management.OperatingSystemMXBean)ManagementFactory.getOperatingSystemMXBean()).getProcessCpuTime()/1e9;
    }
    private static Path path(String name){return Paths.get(directory,name);}
    private static void write(String name,String text) throws IOException {
        Path target=path(name);Files.createDirectories(target.getParent());
        Path temp=Paths.get(target.toString()+".tmp");Files.writeString(temp,text);
        Files.move(temp,target,StandardCopyOption.REPLACE_EXISTING,StandardCopyOption.ATOMIC_MOVE);
    }
    private static void waitFor(String name) throws IOException {
        double deadline=clock()+Args.real("timeout",600);
        while(!Files.exists(path(name))) {
            if(clock()>deadline)throw new IOException("Experiment boundary timed out: "+name);
            LockSupport.parkNanos(2_000_000);
            if(Thread.currentThread().isInterrupted())throw new InterruptedIOException();
        }
    }
    private static String sample(){
        return String.format(Locale.ROOT,"%.12f %d %d %d",cpu()-overheadCPU,
            Transport.sent.get(),Transport.received.get(),ProcessHandle.current().pid());
    }
    public static void workerBoundary(int tree) throws IOException {
        if(!enabled())return;
        double begin=cpu();
        write("tree_checkpoints/"+tree+"_"+role+".sample",sample());
        waitFor("tree_checkpoints/ack_"+tree);
        overheadCPU+=cpu()-begin;
    }
    public static void ownerIdle() throws IOException {
        if(!enabled())return;
        int last=-1;double deadline=clock()+Args.real("timeout",600);
        while(!Files.exists(path("owners_done"))) {
            double begin=cpu();
            Path request=path("tree_checkpoints/request");
            if(Files.exists(request)) {
                int sequence=Integer.parseInt(Files.readString(request).trim());
                if(sequence>last) {
                    write("tree_checkpoints/"+sequence+"_"+role+".sample",sample());last=sequence;
                }
            }
            overheadCPU+=cpu()-begin;
            if(clock()>deadline)throw new IOException("Owner waiting for experiment completion");
            LockSupport.parkNanos(5_000_000);
        }
        finish();
    }
    private static List<double[]> collect(int tree) throws IOException {
        List<double[]> samples=new ArrayList<>();
        String own=sample();write("tree_checkpoints/request",Integer.toString(tree));
        List<String> roles=new ArrayList<>();roles.add("active");roles.add("cloud");
        for(int i=0;i<Args.integer("owners",3);i++)roles.add("owner_"+i);
        for(String peer:roles) {
            String value=own;
            if(!peer.equals(role)) {
                String file="tree_checkpoints/"+tree+"_"+peer+".sample";waitFor(file);value=Files.readString(path(file));
            }
            String[] fields=value.trim().split("\\s+");double[] result=new double[4];
            for(int i=0;i<4;i++)result[i]=Double.parseDouble(fields[i]);samples.add(result);
        }
        return samples;
    }
    public static void startTraining() throws IOException {
        if(!enabled())return;
        double begin=cpu();baseline=collect(0);
        write("tree_checkpoints/ack_0","continue");overheadCPU+=cpu()-begin;
        setupSeconds=clock()-began;startWall=clock();overheadWall=0;
    }
    public static void treeBoundary(int tree) throws IOException {
        if(!enabled())return;
        double wall=clock()-startWall-overheadWall,begin=cpu(),started=clock();
        List<double[]> samples=collect(tree);
        double totalCPU=0;long bytes=0,setupBytes=0;StringBuilder roles=new StringBuilder();
        for(int i=0;i<samples.size();i++) {
            double[] s=samples.get(i),b=baseline.get(i);
            double deltaCPU=Math.max(0,s[0]-b[0]);long deltaBytes=(long)(s[1]-b[1]);
            if(deltaBytes<0)throw new IOException("Nonmonotonic byte count");
            totalCPU+=deltaCPU;bytes+=deltaBytes;setupBytes+=(long)b[1];
            if(i>0)roles.append(',');String name=i==0?"active":i==1?"cloud":"owner_"+(i-2);
            roles.append('"').append(name).append("\":{\"cpu_seconds\":").append(deltaCPU)
                 .append(",\"sent_bytes\":").append(deltaBytes).append('}');
        }
        points.add("{\"trees\":"+tree+",\"training_seconds\":"+wall+",\"training_cpu_seconds\":"+totalCPU+
            ",\"training_wire_bytes\":"+bytes+",\"roles\":{"+roles+"}}");
        write("tree_checkpoints/cumulative.json","{\"method\":\"Java one training; quiescent completed-tree boundaries\",\"setup_wire_bytes\":"+
            setupBytes+",\"points\":["+String.join(",",points)+"]}");
        write("tree_checkpoints/ack_"+tree,"continue");
        overheadCPU+=cpu()-begin;overheadWall+=clock()-started;
        System.out.println("TREE_CHECKPOINT trees="+tree+" wall="+wall+" sent="+bytes);
    }
    public static void predictionSeconds(double value){predictionSeconds=value;}
    public static void releaseOwners() throws IOException {if(enabled())write("owners_done","done");}
    public static void finish() throws IOException {
        if(!enabled())return;
        write(role+".native.json","{\"role\":\""+role+"\",\"pid\":"+ProcessHandle.current().pid()+
            ",\"sent_bytes\":"+Transport.sent.get()+",\"received_bytes\":"+Transport.received.get()+
            ",\"cpu_seconds\":"+(cpu()-overheadCPU)+",\"setup_seconds\":"+setupSeconds+
            ",\"prediction_seconds\":"+predictionSeconds+"}");
    }
}
