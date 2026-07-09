# DevOps: The Complete Tactical & Deep Dive Guide

> [!IMPORTANT]
> **The DevOps Mindset**: DevOps is not just a toolchain; it is the automation of software delivery. Your goal is to build reliable, repeatable, and secure pipelines that take code from a developer's machine and run it automatically in the cloud.

---

## ⏱️ Part 1: The 4-Hour Tactical Plan
If you only have 4 hours to learn DevOps, focus strictly on the "glue" that connects software to servers. Do not get bogged down in enterprise-scale tools immediately.

* **Hour 1**: Containerization (Docker) & Local Runtime
* **Hour 2**: Infrastructure as Code (Terraform) & Cloud Basics
* **Hour 3**: CI/CD (GitHub Actions) & Deployment Pipeline
* **Hour 4**: The Golden Exercise Integration & Troubleshooting

---

## 🛠️ The Core Pillars (What to Learn First)

### 1. Containerization (Docker)
In modern development, **containers are the standard units of deployment**. If it runs in Docker on your laptop, it will run in Docker on any cloud server.
* **Why it matters**: It solves the "it works on my machine" problem by packaging the application together with its operating system dependencies.
* **Key Commands**:
  ```bash
  docker build -t my-app .           # Build an image from a Dockerfile in the current directory
  docker run -p 8080:8080 my-app     # Run the container, mapping port 8080 on the host to 8080 inside
  docker ps                          # List running containers
  docker logs <container_id>         # Check logs of a container
  docker exec -it <container_id> sh  # Open an interactive shell inside a running container
  ```

### 2. Infrastructure as Code (Terraform)
Never click buttons manually in a cloud console (AWS, Azure, GCP) to create servers. You will forget what you clicked, it is not repeatable, and it cannot be version-controlled.
* **Why it matters**: You declare your servers, databases, and networks as code. Terraform reads your configuration and builds the exact environment.
* **Key Lifecycle Steps**:
  1. `terraform init` (Downloads the cloud provider plugins)
  2. `terraform plan` (Shows you what it will build before it builds it)
  3. `terraform apply` (Creates the infrastructure in the cloud)
  4. `terraform destroy` (Tears everything down so you don't get billed)

### 3. CI/CD (GitHub Actions)
Continuous Integration and Continuous Deployment (CI/CD) is the glue. It watches your Git repository. The moment you push code:
* It runs your tests.
* It builds your Docker image.
* It deploys the image to your cloud servers automatically.

---

## 🎯 The One Golden Exercise
Completing this exercise puts you ahead of 70% of people who study DevOps for months because most people study tools in isolation. **This exercise connects them all into a living pipeline.**

We will build a simple web application, containerize it, provision a virtual machine in the cloud via Terraform, and automate the build and deployment using GitHub Actions.

### Architecture Flow
```mermaid
graph LR
    Developer[Developer pushes code] --> GitHub[GitHub Repo]
    GitHub --> GHA[GitHub Actions Runner]
    GHA --> DockerBuild[Builds Docker Image]
    DockerBuild --> DockerHub[Pushes to Container Registry]
    GHA --> SSH[SSH into Cloud VM]
    SSH --> RunApp[Pull & Run Docker Image on VM]
```

---

### Step 1: The Code (Simple API)
Create a file named `app.js`. This is our target web application.

```javascript
const express = require('express');
const app = express();
const PORT = process.env.PORT || 8080;

app.get('/', (req, res) => {
    res.json({ 
        status: "success", 
        message: "Hello, DevOps World!", 
        timestamp: new Date() 
    });
});

app.get('/health', (req, res) => {
    res.status(200).send('OK');
});

app.listen(PORT, () => {
    console.log(`Application running on port ${PORT}`);
});
```

Create a minimal `package.json` to manage dependencies:
```json
{
  "name": "devops-crash-course",
  "version": "1.0.0",
  "main": "app.js",
  "dependencies": {
    "express": "^4.19.2"
  },
  "scripts": {
    "start": "node app.js"
  }
}
```

---

### Step 2: The Container (`Dockerfile`)
We need to package the application so it runs identically everywhere. Create a file named `Dockerfile` (no extension):

```dockerfile
# Step 1: Use a lightweight Node.js base image
FROM node:20-alpine

# Step 2: Set the working directory inside the container
WORKDIR /app

# Step 3: Copy dependency manifests first to leverage Docker layer caching
COPY package*.json ./

# Step 4: Install only production dependencies
RUN npm ci --only=production

# Step 5: Copy the rest of the application code
COPY app.js .

# Step 6: Expose the port the app runs on
EXPOSE 8080

# Step 7: Define how to run the application
CMD ["node", "app.js"]
```

> [!TIP]
> **Docker Layer Caching**: Copying `package.json` and running `npm ci` *before* copying the rest of the code is a crucial optimization. If you only change `app.js`, Docker skips the dependency installation step during the next build, making your pipeline significantly faster.

---

### Step 3: The Infrastructure (Terraform)
We will target **AWS** to provision a server. Create a file named `main.tf`:

```hcl
terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = "us-east-1"
}

# 1. Create a Security Group to allow Web Traffic & SSH
resource "aws_security_group" "web_sg" {
  name        = "devops-course-sg"
  description = "Allow inbound HTTP and SSH traffic"

  ingress {
    description = "HTTP traffic"
    from_port   = 8080
    to_port     = 8080
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    description = "SSH traffic"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# 2. Find the latest Ubuntu AMI image
data "aws_ami" "ubuntu" {
  most_recent = true
  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"]
  }
  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
  owners = ["099720109477"] # Canonical ID
}

# 3. Create the EC2 Virtual Machine
resource "aws_instance" "app_server" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = "t2.micro" # Free-tier eligible VM
  vpc_security_group_ids = [aws_security_group.web_sg.id]
  key_name               = "my-deployer-key" # Create this key pair in AWS Console first

  # Bootstrap script to install Docker on startup
  user_data = <<-EOF
              #!/bin/bash
              apt-get update
              apt-get install -y docker.io
              systemctl start docker
              systemctl enable docker
              usermod -aG docker ubuntu
              EOF

  tags = {
    Name = "DevOpsCrashCourseServer"
  }
}

# 4. Output the public IP so we know where to deploy
output "server_public_ip" {
  value       = aws_instance.app_server.public_ip
  description = "The public IP address of the deployed server"
}
```

---

### Step 4: The Pipeline (GitHub Actions)
We will automate the build, push, and deployment. Create `.github/workflows/deploy.yml`:

```yaml
name: CI/CD Pipeline

on:
  push:
    branches: [ main ]

jobs:
  build-and-deploy:
    runs-on: ubuntu-latest

    steps:
    # 1. Check out the source code
    - name: Checkout Code
      uses: actions/checkout@v4

    # 2. Log in to Docker Hub (or GitHub Container Registry)
    - name: Log in to Docker Hub
      uses: docker/login-action@v3
      with:
        username: ${{ secrets.DOCKER_USERNAME }}
        password: ${{ secrets.DOCKER_PASSWORD }}

    # 3. Build the Docker Image and Push it
    - name: Build and Push Docker Image
      uses: docker/build-push-action@v5
      with:
        context: .
        push: true
        tags: ${{ secrets.DOCKER_USERNAME }}/devops-app:latest

    # 4. Deploy the application to the AWS VM via SSH
    - name: Deploy to Cloud VM
      uses: appleboy/ssh-action@v1.0.3
      with:
        host: ${{ secrets.SERVER_IP }}
        username: ubuntu
        key: ${{ secrets.SSH_PRIVATE_KEY }}
        script: |
          # Pull the latest image
          docker pull ${{ secrets.DOCKER_USERNAME }}/devops-app:latest
          
          # Stop the existing container if it is running
          docker stop app-runtime || true
          docker rm app-runtime || true
          
          # Run the new container
          docker run -d --name app-runtime -p 8080:8080 ${{ secrets.DOCKER_USERNAME }}/devops-app:latest
```

---

### Step 5: How to Execute (Step-by-Step)

#### Phase 1: Local Setup
1. **Initialize Git**: Initialize a git repository locally, add all code and pipeline configurations, and push it to a new private repository on GitHub.
2. **Create Registry Credentials**: Sign up for a free account on [Docker Hub](https://hub.docker.com/).

#### Phase 2: Deploy Infrastructure
1. **Create an AWS Account**: If you don't have one, create a free-tier eligible account.
2. **Create SSH Keypair**: Go to the EC2 Dashboard on AWS, under "Network & Security", select **Key Pairs**, and create a new key pair named `my-deployer-key` in `.pem` format. Keep the downloaded private key file safe.
3. **Configure AWS CLI credentials**: Set up your local AWS credentials.
4. **Deploy Server**: Run `terraform init` followed by `terraform apply` in your terminal. Note down the public IP address displayed in the outputs.

#### Phase 3: Configure GitHub Secrets
Go to your GitHub repository -> **Settings** -> **Secrets and variables** -> **Actions** and add the following repository secrets:
* `DOCKER_USERNAME`: Your Docker Hub username.
* `DOCKER_PASSWORD`: Your Docker Hub password/access token.
* `SERVER_IP`: The public IP output by Terraform.
* `SSH_PRIVATE_KEY`: The contents of the `.pem` private key file you downloaded from AWS.

#### Phase 4: Trigger the Pipeline
1. Make a small change to the text in `app.js` (e.g. change the message).
2. Commit and push the changes to your main branch:
   ```bash
   git add .
   git commit -m "feat: trigger deployment"
   git push origin main
   ```
3. Watch the workflow run in your GitHub repository's **Actions** tab.
4. Once completed, visit `http://<SERVER_IP>:8080/` in your browser. You will see your API running live.

---

## 🚀 Part 2: Advanced DevOps Deep Dive

This section covers the advanced architectures, orchestration layers, and automation models that represent modern, enterprise-grade DevOps.

---

### 1. Kubernetes (Orchestration)

#### Theory
While Docker runs individual containers, **Kubernetes (K8s)** manages clusters of hundreds of containers across multiple physical or virtual servers (nodes). K8s handles scaling, high availability, failover, and zero-downtime rolling updates.

* **Pod**: The smallest deployable unit in Kubernetes. A Pod runs one or more containers sharing network and storage resources.
* **Deployment**: Declares the desired state of your application (e.g., "Run 3 replicas of my web app container"). K8s automatically restarts failed pods and handles rolling updates.
* **Service**: An abstract way to expose an application running on a set of Pods as a network service. Provides a stable IP address and acts as a load balancer.

#### K8s YAML Configuration
Here is a complete manifest containing a `Deployment` and a `Service`.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: production-api-deployment
  labels:
    app: production-api
spec:
  replicas: 3 # Run 3 instances for high availability
  selector:
    matchLabels:
      app: production-api
  template:
    metadata:
      labels:
        app: production-api
    spec:
      containers:
      - name: api-container
        image: myregistry/devops-app:v1.2.0
        ports:
        - containerPort: 8080
        # Resource limits prevent a single container from crashing the node
        resources:
          limits:
            cpu: "500m"
            memory: "512Mi"
          requests:
            cpu: "250m"
            memory: "256Mi"
        # Liveness probes check if the container needs to be restarted
        livenessProbe:
          httpGet:
            path: /health
            port: 8080
          initialDelaySeconds: 15
          periodSeconds: 20
        # Readiness probes check if the container is ready to receive traffic
        readinessProbe:
          httpGet:
            path: /health
            port: 8080
          initialDelaySeconds: 5
          periodSeconds: 10
---
apiVersion: v1
kind: Service
metadata:
  name: production-api-service
spec:
  type: ClusterIP # Exposes the service on a cluster-internal IP
  selector:
    app: production-api
  ports:
  - protocol: TCP
    port: 80 # Service listens on port 80
    targetPort: 8080 # Forwards traffic to container port 8080
```

---

### 2. Configuration Management (Ansible)

#### Theory
Instead of writing fragile Bash scripts to configure clean operating systems, **Ansible** uses YAML declarations to describe the state of your infrastructure. It is agentless, meaning it connects via SSH to remote host machines and executes tasks.

* **Inventory**: A list of server IPs, DNS names, and groups.
* **Playbook**: A list of scripts (plays) that execute configuration steps.
* **Idempotence**: Ansible tasks check if a configuration is already active. If yes, it does nothing. This prevents unwanted configuration drifts.

#### Ansible Playbook Configs

##### Inventory (`hosts.ini`)
```ini
[webservers]
192.168.1.100 ansible_user=ubuntu ansible_ssh_private_key_file=~/.ssh/id_rsa
```

##### Playbook (`configure-servers.yml`)
```yaml
---
- name: Configure Web Servers and Install Docker
  hosts: webservers
  become: yes # Run tasks as root (sudo)
  tasks:
    - name: Update apt repository cache
      apt:
        update_cache: yes
        force_apt_get: yes

    - name: Install prerequisite system packages
      apt:
        name:
          - apt-transport-https
          - ca-certificates
          - curl
          - gnupg
          - lsb-release
        state: present

    - name: Add Docker GPG key
      apt_key:
        url: https://download.docker.com/linux/ubuntu/gpg
        state: present

    - name: Add Docker repository
      apt_repository:
        repo: deb [arch=amd64] https://download.docker.com/linux/ubuntu {{ ansible_facts['distribution_release'] }} stable
        state: present

    - name: Install Docker Engine
      apt:
        name: docker-ce
        state: latest

    - name: Ensure Docker service is running and enabled
      service:
        name: docker
        state: started
        enabled: yes

    - name: Add 'ubuntu' user to docker group
      user:
        name: ubuntu
        groups: docker
        append: yes
```

---

### 3. Service Meshes (Istio)

#### Theory
When microservices communicate over a network, things fail. A **Service Mesh** is a dedicated infrastructure layer that intercepts all traffic between services. 
* It injects a tiny network proxy (usually Envoy) alongside every microservice container (the **Sidecar Pattern**).
* It provides features like mutual TLS (mTLS) for encrypted traffic, traffic splitting (e.g., sending 5% of traffic to v2, 95% to v1 for Canary testing), and automatic retries or circuit breakers.

#### Istio VirtualService Config
This configuration instructs Istio to route traffic between two different versions of a microservice using weighted routing.

```yaml
apiVersion: networking.istio.io/v1alpha3
kind: VirtualService
metadata:
  name: application-routing
spec:
  hosts:
  - "app.example.com"
  gateways:
  - app-gateway
  http:
  - route:
    - destination:
        host: my-app-service
        subset: v1
      weight: 90 # 90% of traffic goes to stable release
    - destination:
        host: my-app-service
        subset: v2
      weight: 10 # 10% of traffic goes to canary release
---
apiVersion: networking.istio.io/v1alpha3
kind: DestinationRule
metadata:
  name: application-subsets
spec:
  host: my-app-service
  subsets:
  - name: v1
    labels:
      version: "1.0.0"
  - name: v2
    labels:
      version: "2.0.0"
```

---

### 4. GitOps (ArgoCD)

#### Theory
Traditionally, a CI/CD pipeline pushes updates to the cloud (e.g., using `kubectl apply` in GitHub Actions). This is called **Push-Based CD**. 
**GitOps** flips this script. An agent runs inside your Kubernetes cluster (e.g., ArgoCD) and pulls state updates. 
* The Git repository is treated as the **Single Source of Truth** for infrastructure.
* If a developer updates the deployment YAML file in Git, ArgoCD notices the difference, pulls the new spec, and syncs the cluster.
* If someone manually changes a configuration directly inside the cluster, ArgoCD detects the "drift" and automatically overwrites it back to what matches the Git commit.

#### ArgoCD Application Spec
This resource runs inside Kubernetes to register GitOps tracking on your code repository.

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata:
  name: devops-gitops-app
  namespace: argocd
spec:
  project: default
  source:
    repoURL: 'https://github.com/my-org/gitops-infra-repo.git'
    targetRevision: HEAD
    path: kubernetes/overlays/production # Folder containing deployment files
  destination:
    server: 'https://kubernetes.default.svc'
    namespace: production
  syncPolicy:
    automated:
      prune: true # Delete resources that are deleted in Git
      selfHeal: true # Overwrite manual changes made directly in the cluster
```

---

### 5. Enterprise Observability (Prometheus & Grafana)

#### Theory
In DevOps, you can't manage what you don't measure. Observability is split into:
1. **Metrics**: Numerical indicators over time (CPU usage, HTTP requests count, response times).
2. **Logs**: Raw text files tracking execution paths.
3. **Traces**: End-to-end journey maps of requests passing through microservices.

**Prometheus** is a metric collection engine that scrapes numerical metrics from configured endpoints using a pull model. **Grafana** connects to Prometheus and acts as the visualization UI dashboard.

#### Observability Config & App Endpoint

##### Node.js Application Metric Exposer
```javascript
const express = require('express');
const client = require('prom-client'); // Node.js Prometheus library

const app = express();
const register = new client.Registry();

// Enable default metrics (CPU, Memory, Event Loop Lag)
client.collectDefaultMetrics({ register });

// Define a custom metric for HTTP Requests
const httpRequestCounter = new client.Counter({
    name: 'http_requests_total',
    help: 'Total number of HTTP requests processed',
    labelNames: ['method', 'status']
});
register.registerMetric(httpRequestCounter);

app.get('/api/data', (req, res) => {
    httpRequestCounter.inc({ method: 'GET', status: '200' });
    res.send({ data: "Hello, Observability!" });
});

// Prometheus scrapes this route
app.get('/metrics', async (req, res) => {
    res.set('Content-Type', register.contentType);
    res.end(await register.metrics());
});

app.listen(9090);
```

##### Prometheus Scrape Config (`prometheus.yml`)
```yaml
global:
  scrape_interval: 15s # Scrape targets every 15 seconds

scrape_configs:
  - job_name: 'nodejs-api'
    static_configs:
      - targets: ['api-service:9090'] # Points to node app running on port 9090
```

---

### 6. DevSecOps (Security & Vulnerability Scanning)

#### Theory
DevSecOps shifts security to the left, meaning security checks are integrated early in the software development lifecycle instead of running as an afterthought.
* **SAST (Static Application Security Testing)**: Scans source code for potential vulnerabilities (e.g., SQL injections, hardcoded passwords).
* **Container Scanning**: Scans Docker base images for insecure software dependencies.
* **Secret Detection**: Scans Git commits to ensure keys, credentials, or certificates were not committed.

#### Trivy & GitLeaks inside GitHub Actions
This configuration executes secret scanning and container image scanning before pushing code to production.

```yaml
name: Security Scan CI

on: [push]

jobs:
  security-audit:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout Code
        uses: actions/checkout@v4
        with:
          fetch-depth: 0 # Fetch all history for secret detection to scan past commits

      # 1. Scan for leaked secrets in the Git history
      - name: Gitleaks Secret Detection
        uses: gitleaks/gitleaks-action@v2
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}

      # 2. Build the local image to scan
      - name: Build local test Docker image
        run: docker build -t devops-app:local .

      # 3. Scan the built container image for operating system vulnerabilities
      - name: Scan Image for Vulnerabilities using Trivy
        uses: aquasecurity/trivy-action@master
        with:
          image-ref: 'devops-app:local'
          format: 'table'
          exit-code: '1' # Fail the pipeline if HIGH or CRITICAL issues are found
          ignore-unfixed: true
          severity: 'HIGH,CRITICAL'
```
