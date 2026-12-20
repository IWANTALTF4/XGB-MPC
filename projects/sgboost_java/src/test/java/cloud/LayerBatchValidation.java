package cloud;

import FE.FE;
import TreeLink.TreeLink;
import XGBoost.xgboost;
import cloud.CloudServiceProvider;
import dataowner.DataOrganizer;
import java.io.*;
import java.lang.reflect.*;
import java.math.*;
import java.util.*;
import java.util.concurrent.*;


public class LayerBatchValidation {
    static final int N=64;
    static void set(Object obj,String key,Object value) throws Exception {
        Field f=obj.getClass().getDeclaredField(key);f.setAccessible(true);f.set(obj,value);
    }
    static Object call(Object obj,String key,Class<?>[] types,Object... args) throws Exception {
        Method m=obj.getClass().getDeclaredMethod(key,types);m.setAccessible(true);
        try{return m.invoke(obj,args);}catch(InvocationTargetException e){throw new RuntimeException(e.getCause());}
    }
    static class Counter extends FilterOutputStream {
        long bytes;
        Counter(OutputStream output){super(output);}
        public void write(int value)throws IOException{out.write(value);bytes++;}
        public void write(byte[] value,int start,int count)throws IOException{out.write(value,start,count);bytes+=count;}
    }
    static class Run {
        TreeLink[] trees; double[] weights; long bytes; double seconds; int nodes, rounds;
    }
    static String signature(TreeLink node) {
        if(node.leftNode==null)return "leaf:"+Arrays.toString(node.data)+":"+node.weight;
        return Arrays.toString(node.feature)+"("+signature(node.leftNode)+","+signature(node.rightNode)+")";
    }
    static int nodes(TreeLink node){return node.leftNode==null ? 0 : 1+nodes(node.leftNode)+nodes(node.rightNode);}
    static int layers(TreeLink node){return node.leftNode==null ? 0 : 1+Math.max(layers(node.leftNode),layers(node.rightNode));}
    static Run run(FE privateFE,int owners,int depth,int minLeaf,boolean layer)throws Exception {
        DataOrganizer organizer=new DataOrganizer();
        organizer.dataNumber=N;
        call(organizer,"modelinit",new Class<?>[]{int.class,int.class,double.class,BigDecimal.class,int.class,int.class},
             3,2,.3,BigDecimal.ONE,depth,minLeaf);
        Field xf=DataOrganizer.class.getDeclaredField("XGBoost");xf.setAccessible(true);
        xgboost model=(xgboost)xf.get(organizer);
        model.TrueY=new double[N];
        Random rng=new Random(378);
        LinkedHashMap<String,int[][]> local=new LinkedHashMap<>(),orgShares=new LinkedHashMap<>(),cloudShares=new LinkedHashMap<>();
        LinkedHashMap<String,BigInteger[]> keys=new LinkedHashMap<>();
        for(int f=0;f<2;f++){
            int[][] bins=new int[4][N];
            for(int b=0;b<4;b++)for(int i=0;i<N;i++)bins[b][i]=((i*(2*f+1))%N)<(b+1)*N/4 ? 1:0;
            local.put("organize"+f,bins);
        }
        for(int owner=0;owner<owners;owner++) {
            int[][] a=new int[4][N],b=new int[4][N];
            for(int k=0;k<4;k++)for(int i=0;i<N;i++) {
                int membership=((i*(owner*2+3))%N)/(N/4)==k ? 1:0;
                a[k][i]=membership==1 ? 0 : rng.nextInt(2);
                b[k][i]=1-membership-a[k][i];
            }
            String key="Dos"+owner+"0";
            BigInteger[] derived=new BigInteger[4];
            for(int k=0;k<4;k++){
                BigInteger[] mask=new BigInteger[N];
                for(int i=0;i<N;i++)mask[i]=BigInteger.valueOf(b[k][i]);
                derived[k]=privateFE.InnerProduct(mask);
            }
            orgShares.put(key,a);cloudShares.put(key,b);keys.put(key,derived);
        }
        for(int i=0;i<N;i++) model.TrueY[i]=((i*13)%23<10) ? 1:0;
        set(organizer,"FE",privateFE);set(organizer,"BucketFromLocal",local);set(organizer,"BucketFromDOs",orgShares);
        CloudServiceProvider cloud=new CloudServiceProvider();
        call(cloud,"systemInit",new Class<?>[]{});
        FE publicFE=new FE(); publicFE.k1=N;publicFE.g=privateFE.g;publicFE.p=privateFE.p;
        publicFE.DiscreteTable(100,N);
        set(cloud,"FE",publicFE);set(cloud,"XGBoost",model);set(cloud,"BucketFromDOs",cloudShares);set(cloud,"KeyDer",keys);
        PipedInputStream cin=new PipedInputStream(2*1024*1024),ain=new PipedInputStream(2*1024*1024);
        Counter aout=new Counter(new PipedOutputStream(cin)),cout=new Counter(new PipedOutputStream(ain));
        ObjectOutputStream ao=new ObjectOutputStream(aout),co=new ObjectOutputStream(cout);
        ObjectInputStream ci=new ObjectInputStream(cin),ai=new ObjectInputStream(ain);
        Run result=new Run();result.trees=new TreeLink[2];
        ExecutorService worker=Executors.newSingleThreadExecutor(task->{Thread t=new Thread(task);t.setDaemon(true);return t;});
        long started=System.nanoTime();
        try {
            for(int tree=0;tree<2;tree++) {
                model.caculategh();model.EnLargegh();
                final int index=tree;
                Future<?> future=worker.submit(()->{
                    try {
                        if(layer)call(cloud,"trainLayers",new Class<?>[]{int.class,Linkdict.class,ObjectOutputStream.class,ObjectInputStream.class},index,new Linkdict(),co,ci);
                        else call(cloud,"splictNode",new Class<?>[]{ObjectOutputStream.class,ObjectInputStream.class,int.class,int.class,Linkdict.class},co,ci,1,1,new Linkdict());
                    }catch(Exception e){try{cout.close();}catch(IOException ignored){}throw new RuntimeException(e);}
                });
                int[] bit=new int[N];Arrays.fill(bit,1);
                TreeLink root=new TreeLink(bit,null,null);
                if(layer)call(organizer,"splitLayers",new Class<?>[]{TreeLink.class,int.class,ObjectOutputStream.class,ObjectInputStream.class},root,tree,ao,ai);
                else call(organizer,"splictNode",new Class<?>[]{TreeLink.class,int.class,ObjectOutputStream.class,ObjectInputStream.class,int[].class,int.class,int.class,int.class},root,1,ao,ai,bit,1,tree,1);
                future.get(30,TimeUnit.SECONDS);
                result.trees[tree]=root;result.nodes+=nodes(root);result.rounds+=layer ? layers(root):nodes(root);
                model.sigmoid();
            }
            result.seconds=(System.nanoTime()-started)/1e9;
            result.bytes=aout.bytes+cout.bytes;result.weights=model.weight.clone();
            return result;
        }finally{worker.shutdownNow();ao.close();co.close();ci.close();ai.close();}
    }
    public static void main(String[] args)throws Exception {
        if(args.length==2) {
            TreeLink[][] models=new TreeLink[2][];
            for(int i=0;i<2;i++)try(ObjectInputStream input=new ObjectInputStream(new FileInputStream(args[i]))) {
                models[i]=(TreeLink[])input.readObject();
            }
            if(models[0].length!=models[1].length)throw new AssertionError("Different forest sizes");
            for(int i=0;i<models[0].length;i++)
                if(!signature(models[0][i]).equals(signature(models[1][i])))throw new AssertionError("Different serialized tree "+i);
            System.out.println("TCP serialized trees, node memberships and weights identical: true");
            return;
        }
        System.setProperty("sgboost.threads","4");
        FE fe=new FE();fe.FEInitialization(2048,N);
        for(int[] settings:new int[][]{{1,1,0},{1,2,0},{3,4,0},{3,4,16},{3,6,8}}) {
            Run node=run(fe,settings[0],settings[1],settings[2],false);
            Run layer=run(fe,settings[0],settings[1],settings[2],true);
            for(int i=0;i<2;i++)if(!signature(node.trees[i]).equals(signature(layer.trees[i])))throw new AssertionError("Different tree "+i);
            if(!Arrays.equals(node.weights,layer.weights))throw new AssertionError("Different train weights");
            System.out.printf(java.util.Locale.ROOT,"CHECK owners=%d depth=%d min_leaf=%d trees=2 identical=true nodes=%d node_rounds=%d layer_rounds=%d node_bytes=%d layer_bytes=%d node_seconds=%.6f layer_seconds=%.6f%n",
                settings[0],settings[1],settings[2],node.nodes,node.rounds,layer.rounds,node.bytes,layer.bytes,node.seconds,layer.seconds);
        }
    }
}
