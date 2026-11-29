function heli_exchange(block)
block.NumInputPorts=3; block.NumOutputPorts=1;
for port=1:3
    block.InputPort(port).Dimensions=3;
    block.InputPort(port).DirectFeedthrough=false;
end
block.OutputPort(1).Dimensions=3; block.SampleTimes=[0.02 0];
block.RegBlockMethod('Outputs',@sendCommand);
block.RegBlockMethod('Update',@sampleFeedback);
end

function sendCommand(block)
global heliLink
block.OutputPort(1).Data=heliLink.command(:);
end

function sampleFeedback(block)
global heliLink
time=block.CurrentTime;
row=[time,reshape(block.InputPort(1).Data,1,3),reshape(block.InputPort(2).Data,1,3),reshape(block.InputPort(3).Data,1,3)];
heliLink.trace(end+1,:)=row;
if time+1e-8 < heliLink.request.start+heliLink.request.duration, return; end
heliLink.writer.println(jsonencode(heliLink.trace));
req=jsondecode(char(heliLink.reader.readLine()));heliLink.request=req;
if strcmp(req.op,'close') || req.start==0
    error('heli:finish','Requested end of recorded flight');
end
assert(abs(req.start-time)<1e-7);heliLink.command=req.command;heliLink.trace=row;
end
