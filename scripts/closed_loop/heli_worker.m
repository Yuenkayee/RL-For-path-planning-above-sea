function heli_worker(port)
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
plant = fullfile(root,'external','inner_loop');
addpath(fullfile(plant,'algorithm'),fullfile(plant,'model'));
model = 'HELI_CONT_V_NED';
socket = java.net.Socket('127.0.0.1',port);
reader = java.io.BufferedReader(java.io.InputStreamReader(socket.getInputStream()));
writer = java.io.PrintWriter(socket.getOutputStream(),true);
try
    params = load(fullfile(plant,'datas','landingParam.mat'));
    transform=nedVelToBody();
    assert(norm(step(transform,[1;0;0],[0;0;0])-[1;0;0])<1e-9);
    assert(norm(step(transform,[0;1;0],[0;0;pi/2])-[1;0;0])<1e-9);
    names = fieldnames(params);
    for idx=1:numel(names), assignin('base',names{idx},params.(names{idx})); end
    copyfile(fullfile(plant,'simu',[model '.slx']),fullfile(pwd,[model '.slx']));
    load_system(fullfile(pwd,[model '.slx']));
    sub = [model '/HELI_CONT'];
    add_block('simulink/Sinks/Out1',[sub '/attitude']);
    add_line(sub,'From1/1','attitude/1','autorouting','on');
    add_block('simulink/Sinks/Out1',[sub '/physicalVelocity']);
    add_line(sub,'UWV_CONT/1','physicalVelocity/1','autorouting','on');
    delete_line(model,'In1/1','HELI_CONT/1');delete_block([model '/In1']);
    add_block('simulink/User-Defined Functions/Level-2 MATLAB S-Function',[model '/bridge'],'FunctionName','heli_exchange');
    add_line(model,'bridge/1','HELI_CONT/1');add_line(model,'HELI_CONT/1','bridge/1');add_line(model,'HELI_CONT/2','bridge/2');
    add_line(model,'HELI_CONT/3','bridge/3');
    set_param(model,'SignalLogging','off','SaveOutput','off','SaveTime','off','SaveState','off','SaveFinalState','off','LoadExternalInput','off');
    global heliLink
    heliLink=struct('reader',reader,'writer',writer,'request',[]);
    writer.println('"ready"');
    while true
        if isempty(heliLink.request), req=jsondecode(char(reader.readLine())); else, req=heliLink.request; end
        if strcmp(req.op,'close'), break; end
        assert(req.start==0);heliLink.request=req;heliLink.command=req.command;heliLink.trace=[];
        try
            evalc('sim(model,''StopTime'',''inf'');');
        catch simulationError
            if ~strcmp(heliLink.request.op,'close'), rethrow(simulationError); end
        end
    end
catch err
    writer.println(jsonencode(struct('error',getReport(err,'extended','hyperlinks','off'))));
end
if bdIsLoaded(model), close_system(model,0); end
socket.close();
end
