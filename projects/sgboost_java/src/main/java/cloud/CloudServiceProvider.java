package cloud;

import FE.FE;
import SHE.SHE;
import TreeLink.TreeLink;
import XGBoost.xgboost;
import cloud.Linkdict;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.LinkedHashMap;
import java.util.Random;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import utils.utils;
import experiment.Args;
import experiment.LayerBatch;
import java.util.ArrayList;
import java.util.List;

public class CloudServiceProvider {
    private LinkedHashMap<String, BigInteger[]> EncBuckteSplictInformation;
    private LinkedHashMap<String, int[][]> BucketFromDOs;
    private LinkedHashMap<String, BigInteger[]> KeyDer;
    private FE FE;
    private xgboost XGBoost;
    private SHE SHE;
    private LinkedHashMap<String, BigDecimal[]> DataOwnerGH;
    private BigInteger[] Encg;
    private BigInteger[] Engh;
    private String[] GlobalGain;
    private String[] OrganizedGain;
    private BigDecimal[] GH;
    private int[] GlobalBit;
    private int maxGH = 100;
    private int flag;
    public int thread_num = Integer.getInteger("sgboost.threads", Math.min(64, Runtime.getRuntime().availableProcessors()));
    private int serverNumber;
    private ConcurrentHashMap<Integer, BigInteger> AllEncFeatureInformation;
    private BigInteger[] coffe;
    private LinkedHashMap<String, BigInteger[]> EncFeatureInformation;
    private Linkdict[] treedict;
    private LinkedHashMap<String, String> GlobalDataTags;
    private TreeLink[] treeLinks;
    private int paramN = 3;
    public static int corePoolSize = 4;
    public static int maximumPoolSize = 20;
    public static int keepAliveTime = 20;
    public static TimeUnit unit = TimeUnit.MILLISECONDS;
    public static BlockingQueue<Runnable> workQueue = new LinkedBlockingQueue<Runnable>();
    public static ThreadFactory threadFactory = Thread::new;
    public static ThreadPoolExecutor threadPoolExecutor = new ThreadPoolExecutor(corePoolSize, maximumPoolSize, (long)keepAliveTime, unit, workQueue, threadFactory);
    private transient ExecutorService decryptionExecutor;

    private ExecutorService decryptionExecutor() {
        if (decryptionExecutor == null || decryptionExecutor.isShutdown()) {
            decryptionExecutor = Executors.newFixedThreadPool(thread_num, task -> {
                Thread thread = new Thread(task, "sgboost-csp-decrypt");
                thread.setDaemon(true);
                return thread;
            });
        }
        return decryptionExecutor;
    }

    private void systemInit() {
        this.KeyDer = new LinkedHashMap();
        this.BucketFromDOs = new LinkedHashMap();
        this.DataOwnerGH = new LinkedHashMap();
        this.EncBuckteSplictInformation = new LinkedHashMap();
        this.OrganizedGain = new String[5];
        this.GlobalGain = new String[5];
        this.XGBoost = new xgboost();
        System.out.println("CSP \u521d\u59cb\u5316\u5b8c\u6210");
    }

    private void startServerAndRecieveParamsDataOwners(String URL2, int port) throws IOException {
        ServerSocket serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(URL2, port));
        System.out.println("Server:" + serverSocket.getLocalSocketAddress());
        for (int index = this.paramN; index != 0; --index) {
            Socket socket = serverSocket.accept();
            System.out.println("\u5efa\u7acb\u8fde\u63a5:" + socket.getInetAddress() + ":" + socket.getLocalPort());
            ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
            ObjectInputStream objectInputStream = experiment.Transport.input(socket);
            try {
                LinkedHashMap<String, int[][]> map = new LinkedHashMap<>();
                map = (LinkedHashMap)objectInputStream.readObject();
                LinkedHashMap<String, BigInteger[]> keyder = new LinkedHashMap<>();
                keyder = (LinkedHashMap)objectInputStream.readObject();
                LinkedHashMap<String, BigInteger[]> encBuckteSplictInformation = new LinkedHashMap<>();
                encBuckteSplictInformation = (LinkedHashMap)objectInputStream.readObject();
                map.entrySet().stream().forEach(bi -> this.BucketFromDOs.put((String)bi.getKey(), (int[][])bi.getValue()));
                keyder.entrySet().stream().forEach(bi -> this.KeyDer.put((String)bi.getKey(), (BigInteger[])bi.getValue()));
                encBuckteSplictInformation.entrySet().stream().forEach(bi -> this.EncBuckteSplictInformation.put((String)bi.getKey(), (BigInteger[])bi.getValue()));
                System.out.println("\u63a5\u53d7\u79d8\u5bc6\u5206\u6876\u4fe1\u606f\u5b8c\u6210");
            }
            catch (ClassNotFoundException e) {
                e.printStackTrace();
            }
            utils.closeSocketServer(socket);
        }
        serverSocket.close();
    }

    private void createSocketAndRecieveParam(String URL2, int port) throws IOException, ClassNotFoundException {
        ServerSocket serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(URL2, port));
        System.out.println("Server:" + serverSocket.getLocalSocketAddress());
        Socket socket = serverSocket.accept();
        System.out.println("\u8fde\u63a5\u5efa\u7acb\uff1a" + socket.getInetAddress() + ":" + socket.getLocalPort());
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        this.XGBoost = (xgboost)objectInputStream.readObject();
        this.FE = (FE)objectInputStream.readObject();
        LinkedHashMap<String, BigInteger[]> encBuckteSplictInformation = new LinkedHashMap<>();
        encBuckteSplictInformation = (LinkedHashMap)objectInputStream.readObject();
        encBuckteSplictInformation.entrySet().stream().forEach(bi -> this.EncBuckteSplictInformation.put((String)bi.getKey(), (BigInteger[])bi.getValue()));
        System.out.println("\u63a5\u53d7\u6a21\u578b\u53c2\u6570\u5b8c\u6210");
        utils.closeSocketServer(socket);
        serverSocket.close();
    }

    private int createSocketAndRecieveBucket(ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream) throws IOException, ClassNotFoundException {
        this.flag = (Integer)objectInputStream.readObject();
        if (this.flag == 1) {
            this.OrganizedGain = (String[])objectInputStream.readObject();
            this.DataOwnerGH = (LinkedHashMap)objectInputStream.readObject();
            this.GH = new BigDecimal[2];
            this.GH = (BigDecimal[])objectInputStream.readObject();
            this.Encg = new BigInteger[this.XGBoost.trainDataNums];
            this.Encg = (BigInteger[])objectInputStream.readObject();
            this.Engh = new BigInteger[this.XGBoost.trainDataNums];
            this.Engh = (BigInteger[])objectInputStream.readObject();
            System.out.println("\u63a5\u53d7organized\u5206\u88c2\u53c2\u6570\u5b8c\u6210");
        }
        return this.flag;
    }

    private void createSocketAndsendGain(ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream) throws IOException, ClassNotFoundException {
        objectOutputStream.writeObject(this.GlobalGain);
        objectOutputStream.flush();
        if (!this.GlobalGain[0].equals(this.OrganizedGain[0])) {
            this.GlobalBit = winningBucket();
            objectOutputStream.writeObject(this.GlobalBit);
            objectOutputStream.flush();
        }
        System.out.println("\u53d1\u9001organized\u5168\u5c40\u6700\u5927\u589e\u76ca\u4e0e\u5206\u6876\u4fe1\u606f\u5b8c\u6210");
    }

    private int[] winningBucket() {
        this.GlobalBit = new int[this.XGBoost.trainDataNums];
        int[][] BucketBitfromDOs = this.BucketFromDOs.get(this.GlobalGain[0]);
        for (int i = 0; i < this.XGBoost.trainDataNums; ++i) {
            for (int j = 0; j < Integer.valueOf(this.GlobalGain[1]) + 1; ++j) {
                int n = i;
                this.GlobalBit[n] = this.GlobalBit[n] + BucketBitfromDOs[j][i];
            }
        }
        return this.GlobalBit;
    }

    private void trainLayers(int tree, Linkdict dict, ObjectOutputStream output,
                             ObjectInputStream input) throws IOException, ClassNotFoundException {
        int previousDepth=0;
        while(true) {
            Object message=input.readObject();
            if(!(message instanceof LayerBatch.Request)) throw new IOException("Expected layer request");
            LayerBatch.Request request=(LayerBatch.Request)message;
            if(request.tree!=tree) throw new IOException("Mismatched tree");
            if(request.nodes.isEmpty()) {
                if(request.depth!=0) throw new IOException("Invalid tree terminator");
                break;
            }
            if(request.depth!=previousDepth+1 || request.depth>=this.XGBoost.MaxDeep)
                throw new IOException("Invalid layer depth");
            previousDepth=request.depth;
            List<LayerBatch.Result> results=new ArrayList<>();
            java.util.HashSet<Integer> indices=new java.util.HashSet<>();
            for(LayerBatch.Node node:request.nodes) {
                if(node.index<(1<<(request.depth-1)) || node.index>=(1<<request.depth) || !indices.add(node.index))
                    throw new IOException("Invalid/duplicate node index");


                this.OrganizedGain=node.localGain;
                this.DataOwnerGH=node.ownerGH; this.GH=node.totals;
                this.Encg=node.g; this.Engh=node.h;
                this.GlobalGain=this.caculateDOsGain(this.caculateGandH(this.DecryptionBucket()));
                dict.dict.put(node.index-1,this.GlobalGain);
                int[] bucket=this.GlobalGain[0].equals(this.OrganizedGain[0]) ? null : winningBucket();
                results.add(new LayerBatch.Result(node.index,this.GlobalGain,bucket));
            }
            output.writeObject(results); output.flush(); output.reset();
        }
    }

    private LinkedHashMap<String, BigDecimal[]> DecryptionBucket() {
        final LinkedHashMap<String, BigDecimal[]> result = new LinkedHashMap<String, BigDecimal[]>();
        int total_num = 0;
        for (String key : this.BucketFromDOs.keySet()) {
            int length = this.BucketFromDOs.get(key).length;
            BigDecimal[] dataGH = new BigDecimal[length * 2];
            result.put(key, dataGH);
            total_num += length;
        }
        final String[] index = new String[total_num * 2];
        int counter = 0;
        for (String key : this.BucketFromDOs.keySet()) {
            int length = this.BucketFromDOs.get(key).length;
            for (int i = 0; i < length; ++i) {
                index[counter] = key;
                index[++counter] = Integer.toString(i);
                ++counter;
            }
        }
        ExecutorService executorService = this.decryptionExecutor();
        final AtomicInteger next = new AtomicInteger();
        final int candidates = total_num;
        List<Future<?>> tasks = new ArrayList<>();
        for (int worker = 0; worker < Math.min(candidates, thread_num); worker++) {
            tasks.add(executorService.submit(() -> {
                    for (int j = next.getAndIncrement(); j < candidates; j = next.getAndIncrement()) {
                        String key = index[2 * j];
                        int id = Integer.parseInt(index[2 * j + 1]);
                        int[][] bucketbit = CloudServiceProvider.this.BucketFromDOs.get(key);
                        BigInteger G = CloudServiceProvider.this.FE.FEDecryption(CloudServiceProvider.this.Encg, bucketbit[id], CloudServiceProvider.this.KeyDer.get(key)[id]);
                        BigInteger H = CloudServiceProvider.this.FE.FEDecryption(CloudServiceProvider.this.Engh, bucketbit[id], CloudServiceProvider.this.KeyDer.get(key)[id]);
                        G = CloudServiceProvider.this.FE.Sites.get(G);
                        H = CloudServiceProvider.this.FE.Sites.get(H);
                        BigDecimal GG = BigDecimal.valueOf(G.doubleValue() / (double)CloudServiceProvider.this.maxGH);
                        BigDecimal HH = BigDecimal.valueOf(H.doubleValue() / (double)CloudServiceProvider.this.maxGH);
                        BigDecimal[] tmp = (BigDecimal[])result.get(key);
                        tmp[2 * id] = GG;
                        tmp[2 * id + 1] = HH;
                    }
            }));
        }
        try {
            for (Future<?> task : tasks) task.get();
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Bucket decryption interrupted", error);
        } catch (ExecutionException error) {
            throw new IllegalStateException("Bucket decryption failed", error.getCause());
        }
        return result;
    }

    private LinkedHashMap<String, BigDecimal[]> caculateGandH(LinkedHashMap<String, BigDecimal[]> DecryResult) {
        LinkedHashMap<String, BigDecimal[]> GandHleft = new LinkedHashMap<String, BigDecimal[]>();
        for (String key : this.BucketFromDOs.keySet()) {
            BigDecimal[] GHfromOz = this.DataOwnerGH.get(key);
            BigDecimal[] GHfromLocal = DecryResult.get(key);
            BigDecimal[] GHleft = new BigDecimal[GHfromLocal.length];
            for (int i = 0; i < GHfromLocal.length / 2; ++i) {
                if (i == 0) {
                    GHleft[2 * i] = this.GH[0].subtract(GHfromOz[2 * i]).subtract(GHfromLocal[2 * i]);
                    GHleft[2 * i + 1] = this.GH[1].subtract(GHfromOz[2 * i + 1]).subtract(GHfromLocal[2 * i + 1]);
                    continue;
                }
                GHleft[2 * i] = GHleft[2 * (i - 1)].add(this.GH[0]).subtract(GHfromOz[2 * i]).subtract(GHfromLocal[2 * i]);
                GHleft[2 * i + 1] = GHleft[2 * (i - 1) + 1].add(this.GH[1]).subtract(GHfromOz[2 * i + 1]).subtract(GHfromLocal[2 * i + 1]);
            }
            GandHleft.put(key, GHleft);
        }
        return GandHleft;
    }

    public String[] caculateDOsGain(LinkedHashMap<String, BigDecimal[]> GandHleft) {
        String[] MaxLocalGain = new String[]{this.OrganizedGain[0], this.OrganizedGain[1], this.OrganizedGain[2], this.OrganizedGain[3], this.OrganizedGain[4]};
        BigDecimal MaxGain = new BigDecimal(this.OrganizedGain[4]);
        for (String key : GandHleft.keySet()) {
            BigDecimal[] GHleft = GandHleft.get(key);
            for (int i = 0; i < GHleft.length / 2; ++i) {
                BigDecimal Gain = this.XGBoost.caculateGain(GHleft[2 * i], GHleft[2 * i + 1], this.GH[0], this.GH[1]);
                if (Gain.compareTo(MaxGain) != 1) continue;
                MaxLocalGain[0] = key;
                MaxLocalGain[1] = String.valueOf(i);
                MaxLocalGain[2] = String.valueOf(GHleft[0]);
                MaxLocalGain[3] = String.valueOf(GHleft[1]);
                MaxLocalGain[4] = String.valueOf(Gain);
                MaxGain = Gain;
            }
        }
        return MaxLocalGain;
    }

    private void splictNode(ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream, int depth, int nodeindex, Linkdict treedict) throws ClassNotFoundException, IOException {
        if (depth == this.XGBoost.MaxDeep) {
            System.out.println("\u8fbe\u5230\u6700\u5927\u6df1\u5ea6");
        } else {
            ++depth;
            int flag = this.createSocketAndRecieveBucket(objectOutputStream, objectInputStream);
            if (flag == 1) {
                LinkedHashMap<String, BigDecimal[]> DecryResult = new LinkedHashMap();
                DecryResult = this.DecryptionBucket();
                LinkedHashMap<String, BigDecimal[]> GandHleft = new LinkedHashMap();
                GandHleft = this.caculateGandH(DecryResult);
                this.GlobalGain = this.caculateDOsGain(GandHleft);
                treedict.dict.put(nodeindex - 1, this.GlobalGain);
                this.createSocketAndsendGain(objectOutputStream, objectInputStream);
                this.splictNode(objectOutputStream, objectInputStream, depth, 2 * nodeindex + 1, treedict);
                this.splictNode(objectOutputStream, objectInputStream, depth, 2 * nodeindex, treedict);
            } else {
                System.out.println("\u4e0d\u9700\u4e0b\u4e00\u6b21\u5206\u88c2");
            }
        }
    }

    private void trainTree(ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream) throws ClassNotFoundException, IOException {
        this.FE.DiscreteTable(this.maxGH, this.XGBoost.trainDataNums);
        experiment.Export.cloudOrder(this.BucketFromDOs.keySet());
        experiment.Experiment.workerBoundary(0);
        this.treedict = new Linkdict[this.XGBoost.IterNums];
        for (int i = 0; i < this.XGBoost.IterNums; ++i) {
            int depth = 1;
            int nodeindex = 1;
            this.treedict[i] = new Linkdict();
            if(LayerBatch.enabled()) this.trainLayers(i,this.treedict[i],objectOutputStream,objectInputStream);
            else this.splictNode(objectOutputStream, objectInputStream, depth, nodeindex, this.treedict[i]);
            experiment.Experiment.workerBoundary(i+1);
        }
    }

    private void createSocketAndTraintree(String URL2, int port) throws IOException, ClassNotFoundException {
        ServerSocket serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(URL2, port));
        System.out.println("Server:" + serverSocket.getLocalSocketAddress());
        Socket socket = serverSocket.accept();
        System.out.println("\u8fde\u63a5\u5efa\u7acb\uff1a" + socket.getInetAddress() + ":" + socket.getLocalPort());
        ObjectOutputStream objectOutputStream = experiment.Transport.trainingOutput(socket);
        ObjectInputStream objectInputStream = experiment.Transport.trainingInput(socket);
        boolean compatible=Boolean.valueOf(LayerBatch.enabled()).equals(objectInputStream.readObject());
        objectOutputStream.writeObject(compatible); objectOutputStream.flush();
        if(!compatible) throw new IOException("Organizer batching configuration mismatch");
        this.trainTree(objectOutputStream, objectInputStream);
        this.treeLinks = new TreeLink[this.XGBoost.IterNums];
        this.treeLinks = (TreeLink[])objectInputStream.readObject();
        this.GlobalDataTags = (LinkedHashMap)objectInputStream.readObject();
        utils.closeSocketServer(socket);
        serverSocket.close();
    }

    private void createSocketAndUser(String URL2, int port) throws IOException, ClassNotFoundException {
        ServerSocket serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(URL2, port));
        System.out.println("Server:" + serverSocket.getLocalSocketAddress());
        Socket socket = serverSocket.accept();
        System.out.println("\u8fde\u63a5\u5efa\u7acb\uff1a" + socket.getInetAddress() + ":" + socket.getLocalPort());
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        this.EncFeatureInformation = (LinkedHashMap)objectInputStream.readObject();
        this.SHE = (SHE)objectInputStream.readObject();
        this.serverNumber = (Integer)objectInputStream.readObject();
        utils.closeSocketServer(socket);
        serverSocket.close();
    }

    public BigInteger GenerateBigInteger(int lenth) {
        Random rnd = new Random();
        BigInteger a = new BigInteger(lenth, rnd);
        int b = Math.abs(a.intValue());
        BigInteger c = new BigInteger(String.valueOf(b));
        return c;
    }

    public int GenerateCoffe() {
        Random rnd = new Random();
        int r = rnd.nextInt(10);
        int c = r < 5 ? 1 : 0;
        return c;
    }

    public void transientNode(TreeLink treenode, TreeLink localTreeNode, int index) {
        if (localTreeNode.rightNode == null && localTreeNode.leftNode == null) {
            treenode.weight = localTreeNode.weight;
        } else {
            BigInteger r0 = this.GenerateBigInteger(8);
            BigInteger r1 = this.GenerateBigInteger(6);
            treenode.coffe = this.GenerateCoffe();
            int fetureindex = Integer.valueOf(localTreeNode.feature[1]);
            String fetureName = localTreeNode.feature[0];
            BigInteger a = this.EncFeatureInformation.get(this.GlobalDataTags.get(fetureName))[index].add(this.EncBuckteSplictInformation.get(fetureName)[fetureindex]);
            treenode.nowInformation = treenode.coffe == 0 ? a.multiply(r0).add(r1) : a.multiply(r0).multiply(this.coffe[1]).add(r1);
            if (localTreeNode.rightNode != null) {
                TreeLink rightTreeNode;
                treenode.rightNode = rightTreeNode = new TreeLink(null, null, null);
                this.transientNode(treenode.rightNode, localTreeNode.rightNode, index);
            }
            if (localTreeNode.leftNode != null) {
                TreeLink leftTreeNode;
                treenode.leftNode = leftTreeNode = new TreeLink(null, null, null);
                this.transientNode(treenode.leftNode, localTreeNode.leftNode, index);
            }
        }
    }

    private TreeLink[] pallEncSHE(int index) {
        TreeLink[] treeLinks = new TreeLink[this.XGBoost.IterNums];
        for (int i = 0; i < this.XGBoost.IterNums; ++i) {
            treeLinks[i] = new TreeLink(null, null, null);
            this.transientNode(treeLinks[i], this.treeLinks[i], index);
        }
        return treeLinks;
    }

    private ConcurrentHashMap<Integer, TreeLink[]> SecureServer() {
        int nodenum = (int)Math.pow(2.0, this.XGBoost.MaxDeep - 1) - 1;
        for (int i = 0; i < this.XGBoost.IterNums; ++i) {
            this.treedict[i].coffeNumber(this.serverNumber, nodenum);
        }
        ConcurrentHashMap<Integer, TreeLink[]> AllServerInformation = new ConcurrentHashMap<Integer, TreeLink[]>();
        for (int j = 0; j < this.serverNumber; ++j) {
            TreeLink[] treeLinks = this.pallEncSHE(j);
            AllServerInformation.put(j, treeLinks);
        }
        return AllServerInformation;
    }

    public void calculateTreeNodeInformation(TreeLink treeLink, BigInteger EncWeight, int j) {
        if (treeLink.rightNode == null && treeLink.leftNode == null) {
            if (treeLink.weight < 0.0) {
                EncWeight = BigInteger.valueOf((long)(-treeLink.weight * (double)this.maxGH)).multiply(EncWeight).multiply(this.coffe[3]);
                BigInteger oldValues = this.AllEncFeatureInformation.get(j);
                this.AllEncFeatureInformation.replace(j, oldValues, oldValues.add(EncWeight));
            } else {
                EncWeight = BigInteger.valueOf((long)(treeLink.weight * (double)this.maxGH)).multiply(EncWeight);
                BigInteger oldValues = this.AllEncFeatureInformation.get(j);
                this.AllEncFeatureInformation.replace(j, oldValues, oldValues.add(EncWeight));
            }
        } else {
            if (treeLink.coffe == 1) {
                BigInteger ive = treeLink.rightcoffe;
                treeLink.rightcoffe = treeLink.leftcoffe;
                treeLink.leftcoffe = ive;
            }
            if (treeLink.rightNode != null) {
                this.calculateTreeNodeInformation(treeLink.rightNode, EncWeight.multiply(treeLink.rightcoffe), j);
            }
            if (treeLink.leftNode != null) {
                this.calculateTreeNodeInformation(treeLink.leftNode, EncWeight.multiply(treeLink.leftcoffe), j);
            }
        }
    }

    private void calculateTreearray(TreeLink[] treeLinks, int j) {
        for (int i = 0; i < treeLinks.length; ++i) {
            this.calculateTreeNodeInformation(treeLinks[i], BigInteger.ONE, j);
        }
    }

    private void palcalculateTreearray(final ConcurrentHashMap<Integer, TreeLink[]> AllresposeInformation) {
        final int block_size = this.serverNumber / (this.thread_num - 1);
        ExecutorService executorService = Executors.newFixedThreadPool(this.thread_num);
        final CountDownLatch latch = new CountDownLatch(this.thread_num);
        this.AllEncFeatureInformation = new ConcurrentHashMap();
        int i = 0;
        while (i < this.thread_num) {
            final int block_id = i++;
            executorService.execute(new Runnable(){

                @Override
                public void run() {
                    int start_id = block_id * block_size;
                    int end_id = (block_id + 1) * block_size;
                    if (block_id == CloudServiceProvider.this.thread_num - 1) {
                        end_id = CloudServiceProvider.this.serverNumber;
                    }
                    for (int j = start_id; j < end_id; ++j) {
                        CloudServiceProvider.this.AllEncFeatureInformation.put(j, BigInteger.ZERO);
                        TreeLink[] treeLinks = (TreeLink[])AllresposeInformation.get(j);
                        CloudServiceProvider.this.calculateTreearray(treeLinks, j);
                    }
                    latch.countDown();
                }
            });
        }
        try {
            latch.await();
        }
        catch (InterruptedException e) {
            e.printStackTrace();
        }
        executorService.shutdown();
    }

    private void sendANDrecieveServer(String URL2, int port) throws IOException, ClassNotFoundException {
        Socket socket = experiment.Transport.connect(URL2, port);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        System.out.println("\u5df2\u53d1\u9001\u670d\u52a1\u5668\u8fde\u63a5");
        System.out.println("\u5ba2\u6237\u7aef:" + socket.getLocalAddress() + " Port:" + socket.getLocalPort());
        System.out.println("\u670d\u52a1\u5668:" + socket.getInetAddress() + " Port:" + socket.getLocalPort());
        this.coffe = new BigInteger[4];
        this.coffe = (BigInteger[])objectInputStream.readObject();
        ConcurrentHashMap<Integer, TreeLink[]> AllServerInformation = this.SecureServer();
        objectOutputStream.writeObject(AllServerInformation);
        objectOutputStream.flush();
        ConcurrentHashMap AllresposeInformation = new ConcurrentHashMap();
        AllresposeInformation = (ConcurrentHashMap)objectInputStream.readObject();
        this.palcalculateTreearray(AllresposeInformation);
        utils.closeSocketClient(socket);
    }

    private void sendtoUser(String URL2, int port) throws IOException, ClassNotFoundException {
        Socket socket = experiment.Transport.connect(URL2, port);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        System.out.println("\u5df2\u53d1\u9001\u670d\u52a1\u5668\u8fde\u63a5");
        System.out.println("\u5ba2\u6237\u7aef:" + socket.getLocalAddress() + " Port:" + socket.getLocalPort());
        System.out.println("\u670d\u52a1\u5668:" + socket.getInetAddress() + " Port:" + socket.getLocalPort());
        objectOutputStream.writeObject(this.AllEncFeatureInformation);
        objectOutputStream.flush();
        utils.closeSocketClient(socket);
    }

    public static void main(String[] args) throws IOException, ClassNotFoundException, InterruptedException {
        experiment.Experiment.begin();
        CloudServiceProvider cloudServiceProvider = new CloudServiceProvider();
        cloudServiceProvider.paramN = Args.integer("owners", cloudServiceProvider.paramN);
        cloudServiceProvider.systemInit();
        String host = Args.text("host", "127.0.0.1");
        cloudServiceProvider.startServerAndRecieveParamsDataOwners(host, Args.integer("csp-port", 2020));
        cloudServiceProvider.createSocketAndRecieveParam(host, Args.integer("csp-param-port", 2021));
        cloudServiceProvider.createSocketAndTraintree(host, Args.integer("csp-train-port", 2023));
        if(Boolean.getBoolean("sgboost.training-only")) {experiment.Experiment.finish();return;}
        cloudServiceProvider.createSocketAndUser(host, Args.integer("user-csp-port", 2025));
        cloudServiceProvider.sendANDrecieveServer(host, Args.integer("decrypt-port", 8084));
        cloudServiceProvider.sendtoUser(host, Args.integer("user-result-port", 2026));
    }
}
